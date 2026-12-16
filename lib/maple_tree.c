// SPDX-License-Identifier: GPL-2.0+
/*
 * Maple Tree implementation
 * Copyright (c) 2018-2022 Oracle Corporation
 * Authors: Liam R. Howlett <liam@infradead.org>
 *	    Matthew Wilcox <willy@infradead.org>
 * Copyright (c) 2023 ByteDance
 * Author: Peng Zhang <zhangpeng.00@bytedance.com>
 */

/*
 * DOC: Interesting implementation details of the Maple Tree
 *
 * Each node type has a number of slots for entries and a number of slots for
 * pivots.  In the case of dense nodes, the pivots are implied by the position
 * and are simply the slot index + the minimum of the node.
 *
 * In regular B-Tree terms, pivots are called keys.  The term pivot is used to
 * indicate that the tree is specifying ranges.  Pivots may appear in the
 * subtree with an entry attached to the value whereas keys are unique to a
 * specific position of a B-tree.  Pivot values are inclusive of the slot with
 * the same index.
 *
 * A pivot is stored as its delta from the node's implied minimum, in every
 * range node type.  A node's contents are then the same wherever its range
 * sits in the index space, and a node whose range fits in 32 bits can store
 * its pivots as u32: the 32-bit node types.
 *
 *
 * The following illustrates the layout of a range64 nodes slots and pivots.
 *
 *
 *  Slots -> | 0 | 1 | 2 | ... | 12 | 13 | 14 | 15 |
 *           ┬   ┬   ┬   ┬     ┬    ┬    ┬    ┬    ┬
 *           │   │   │   │     │    │    │    │    └─ Implied maximum
 *           │   │   │   │     │    │    │    └─ Pivot 14
 *           │   │   │   │     │    │    └─ Pivot 13
 *           │   │   │   │     │    └─ Pivot 12
 *           │   │   │   │     └─ Pivot 11
 *           │   │   │   └─ Pivot 2
 *           │   │   └─ Pivot 1
 *           │   └─ Pivot 0
 *           └─  Implied minimum
 *
 * Slot contents:
 *  Internal (non-leaf) nodes contain pointers to other nodes.
 *  Leaf nodes contain entries.
 *
 * The location of interest is often referred to as an offset.  All offsets have
 * a slot, but the last offset has an implied pivot from the node above (or the
 * tree's ceiling for the root node).
 *
 * Ranges complicate certain write activities.  When modifying any of
 * the B-tree variants, it is known that one entry will either be added or
 * deleted.  When modifying the Maple Tree, one store operation may overwrite
 * the entire data set, or one half of the tree, or the middle half of the tree.
 *
 */

#include <linux/maple_tree.h>
#include <linux/xarray.h>
#include <linux/types.h>
#include <linux/export.h>
#include <linux/slab.h>
#include <linux/limits.h>
#include <linux/unroll.h>
#include <linux/irqflags.h>
#include <linux/processor.h>
#include <asm/barrier.h>

#define CREATE_TRACE_POINTS
#include <trace/events/maple_tree.h>

#define TP_FCT tracepoint_string(__func__)

static_assert(sizeof(struct maple_node) == 256);

/*
 * Kernel pointer hashing renders much of the maple tree dump useless as tagged
 * pointers get hashed to arbitrary values.
 *
 * If CONFIG_DEBUG_VM_MAPLE_TREE is set we are in a debug mode where it is
 * permissible to bypass this. Otherwise remain cautious and retain the hashing.
 *
 * Userland doesn't know about %px so also use %p there.
 */
#if defined(__KERNEL__) && defined(CONFIG_DEBUG_VM_MAPLE_TREE)
#define PTR_FMT "%px"
#else
#define PTR_FMT "%p"
#endif

#define MA_ROOT_PARENT 1

/*
 * Maple state flags
 * * MA_STATE_PREALLOC		- Preallocated nodes, WARN_ON allocation
 */
#define MA_STATE_PREALLOC	1

/*
 * RCU in-place leaf sequence sentinels: MA_SEQ_MAX retires a leaf via node
 * replacement before wrapping; MA_SEQ_NONE disables in-place reuse.
 */
#define MA_SEQ_NONE		0xffff
#ifdef CONFIG_64BIT
#define MA_SEQ_MAX		0xfffe
#else
#define MA_SEQ_MAX		0xfe
#endif

#define ma_parent_ptr(x) ((struct maple_pnode *)(x))
#define mas_tree_parent(x) ((unsigned long)(x->tree) | MA_ROOT_PARENT)
#define ma_mnode_ptr(x) ((struct maple_node *)(x))
#define ma_enode_ptr(x) ((struct maple_enode *)(x))
static struct kmem_cache *maple_node_cache;

static const u64 mt_max[] = {
	[maple_dense]		= U64_MAX,
	[maple_mdense]		= U64_MAX,
	[maple_mleaf_64]	= U64_MAX,
	[maple_leaf_64]		= U64_MAX,
	[maple_range_64]	= U64_MAX,
	[maple_arange_64]	= U64_MAX,
	[maple_mrange_64]	= U64_MAX,
	[maple_copy]		= U64_MAX,
	[maple_leaf_32]		= U32_MAX,
	[maple_range_32]	= U32_MAX,
	[maple_arange_32]	= U32_MAX,
	[maple_mleaf_32]	= U32_MAX,
	[maple_mrange_32]	= U32_MAX,
};
#define mt_node_max(mt, x) mt_max[mt_node_type(mt, x)]

static const unsigned char mt_slots[] = {
	[maple_dense]		= MAPLE_DENSE_SLOTS,
	[maple_mdense]		= MAPLE_MDENSE_SLOTS,
	[maple_mleaf_64]	= MAPLE_MRANGE64_SLOTS,
	[maple_leaf_64]		= MAPLE_RANGE64_SLOTS,
	[maple_range_64]	= MAPLE_RANGE64_SLOTS,
	[maple_arange_64]	= MAPLE_ARANGE64_SLOTS,
	[maple_mrange_64]	= MAPLE_MRANGE64_SLOTS,
	[maple_copy]		= 3,
	[maple_leaf_32]		= MAPLE_RANGE32_SLOTS,
	[maple_range_32]	= MAPLE_RANGE32_SLOTS,
	[maple_arange_32]	= MAPLE_ARANGE32_SLOTS,
	[maple_mleaf_32]	= MAPLE_MRANGE32_SLOTS,
	[maple_mrange_32]	= MAPLE_MRANGE32_SLOTS,
};
#define mt_slot_count(mt, x) mt_slots[mt_node_type(mt, x)]
#define mas_slot_count(mas, x) mt_slots[mas_node_type(mas, x)]

static const unsigned char mt_pivots[] = {
	[maple_dense]		= 0,
	[maple_mdense]		= 0,
	[maple_mleaf_64]	= MAPLE_MRANGE64_SLOTS - 1,
	[maple_leaf_64]		= MAPLE_RANGE64_SLOTS - 1,
	[maple_range_64]	= MAPLE_RANGE64_SLOTS - 1,
	[maple_arange_64]	= MAPLE_ARANGE64_SLOTS - 1,
	[maple_mrange_64]	= MAPLE_MRANGE64_SLOTS - 1,
	[maple_copy]		= 3,
	[maple_leaf_32]		= MAPLE_RANGE32_SLOTS - 1,
	[maple_range_32]	= MAPLE_RANGE32_SLOTS - 1,
	[maple_arange_32]	= MAPLE_ARANGE32_SLOTS - 1,
	[maple_mleaf_32]	= MAPLE_MRANGE32_SLOTS - 1,
	[maple_mrange_32]	= MAPLE_MRANGE32_SLOTS - 1,
};
#define mt_pivot_count(mt, x) mt_pivots[mt_node_type(mt, x)]

static const unsigned char mt_min_slots[] = {
	[maple_dense]		= MAPLE_DENSE_SLOTS / 2,
	[maple_mdense]		= MAPLE_MDENSE_SLOTS / 2,
	[maple_mleaf_64]	= (MAPLE_MRANGE64_SLOTS / 2) - 2,
	[maple_leaf_64]		= (MAPLE_RANGE64_SLOTS / 2) - 2,
	[maple_range_64]	= (MAPLE_RANGE64_SLOTS / 2) - 2,
	[maple_arange_64]	= (MAPLE_ARANGE64_SLOTS / 2) - 1,
	[maple_mrange_64]	= (MAPLE_MRANGE64_SLOTS / 2) - 2,
	[maple_copy]		= 1, /* Should never be used */
	[maple_leaf_32]		= (MAPLE_RANGE32_SLOTS / 2) - 2,
	[maple_range_32]	= (MAPLE_RANGE32_SLOTS / 2) - 2,
	[maple_arange_32]	= (MAPLE_ARANGE32_SLOTS / 2) - 1,
	[maple_mleaf_32]	= (MAPLE_MRANGE32_SLOTS / 2) - 2,
	[maple_mrange_32]	= (MAPLE_MRANGE32_SLOTS / 2) - 2,
};
#define mas_min_slot_count(mas, x) mt_min_slots[mas_node_type(mas, x)]

/* The tree type bits each base type takes. */
static const unsigned char mt_tree_bits[MAPLE_NODE_TYPE_MASK + 1] = {
	[maple_leaf_64]		= MAPLE_TYPE_MARKS,
	[maple_leaf_32]		= MAPLE_TYPE_MARKS,
	[maple_dense]		= MAPLE_TYPE_MARKS,
	[maple_range_64]	= MAPLE_TYPE_ALLOC | MAPLE_TYPE_MARKS,
	[maple_range_32]	= MAPLE_TYPE_ALLOC | MAPLE_TYPE_MARKS,
};

/* Functions */
static inline struct maple_node *mt_alloc_one(gfp_t gfp)
{
	return kmem_cache_alloc(maple_node_cache, gfp);
}

static inline void mt_free_bulk(size_t size, void __rcu **nodes)
{
	kmem_cache_free_bulk(maple_node_cache, size, (void **)nodes);
}

static void mt_return_sheaf(struct slab_sheaf *sheaf)
{
	kmem_cache_return_sheaf(maple_node_cache, GFP_NOWAIT, sheaf);
}

static struct slab_sheaf *mt_get_sheaf(gfp_t gfp, int count)
{
	return kmem_cache_prefill_sheaf(maple_node_cache, gfp, count);
}

static int mt_refill_sheaf(gfp_t gfp, struct slab_sheaf **sheaf,
		unsigned int size)
{
	return kmem_cache_refill_sheaf(maple_node_cache, gfp, sheaf, size);
}

/*
 * ma_free_rcu() - Use rcu callback to free a maple node
 * @node: The node to free
 *
 * The maple tree uses the parent pointer to indicate this node is no longer in
 * use and will be freed.
 */
static void ma_free_rcu(struct maple_node *node)
{
	WARN_ON(node->parent != ma_parent_ptr(node));
	kfree_rcu(node, rcu);
}

static void mt_set_height(struct maple_tree *mt, unsigned char height)
{
	MT_BUG_ON(mt, height > MAPLE_HEIGHT_MAX);
	mt->ma_flags = (mt->ma_flags & ~MT_FLAGS_HEIGHT_MASK) | height;
}

static unsigned char mas_mt_height(struct ma_state *mas)
{
	return mt_height(mas->tree);
}

static inline unsigned int mt_attr(struct maple_tree *mt)
{
	return mt->ma_flags & ~MT_FLAGS_HEIGHT_MASK;
}

/* The base type an encoded node stores; the tree completes it. */
static __always_inline unsigned char mte_base_type(
		const struct maple_enode *entry)
{
	return ((unsigned long)entry >> MAPLE_NODE_TYPE_SHIFT) &
		MAPLE_NODE_TYPE_MASK;
}

static __always_inline enum maple_type mas_node_type(
		const struct ma_state *mas, const struct maple_enode *entry)
{
	unsigned char type = mte_base_type(entry);

	return type | (mas->tree_type & mt_tree_bits[type]);
}

static inline enum maple_type mt_node_type(const struct maple_tree *mt,
		const struct maple_enode *entry)
{
	unsigned char type = mte_base_type(entry);

	return type | (mt_tree_type(mt) & mt_tree_bits[type]);
}

static __always_inline bool ma_is_dense(const enum maple_type type)
{
	return type == maple_dense || type == maple_mdense;
}

static __always_inline bool node_is_32b(const enum maple_type type)
{
	return type == maple_leaf_32 || type == maple_range_32 ||
	       type == maple_arange_32 || type == maple_mleaf_32 ||
	       type == maple_mrange_32;
}

/* node_transition_type() - Promote @type to its 64-bit pivot variant. */
static __always_inline enum maple_type
node_transition_type(const enum maple_type type)
{
	switch (type) {
	case maple_leaf_32:
		return maple_leaf_64;
	case maple_range_32:
		return maple_range_64;
	case maple_arange_32:
		return maple_arange_64;
	case maple_mleaf_32:
		return maple_mleaf_64;
	case maple_mrange_32:
		return maple_mrange_64;
	default:
		return type;
	}
}

/*
 * node_born_type() - Return the 32-bit or 64-bit variant of @type for @span.
 */
static __always_inline enum maple_type
node_born_type(const enum maple_type type, u64 span)
{
	if (span > U32_MAX)
		return node_transition_type(type);

	switch (type) {
	case maple_leaf_64:
		return maple_leaf_32;
	case maple_range_64:
		return maple_range_32;
	case maple_arange_64:
		return maple_arange_32;
	case maple_mleaf_64:
		return maple_mleaf_32;
	case maple_mrange_64:
		return maple_mrange_32;
	default:
		return type;
	}
}

static __always_inline bool ma_is_leaf(const enum maple_type type)
{
	return (type & MAPLE_NODE_TYPE_MASK) < maple_range_64;
}

static __always_inline bool mte_is_leaf(const struct maple_enode *entry)
{
	return ma_is_leaf(mte_base_type(entry));
}

static __always_inline bool ma_is_parent(const enum maple_type type)
{
	return !ma_is_leaf(type) && (type != maple_copy);
}

/*
 * We also reserve values with the bottom two bits set to '10' which are
 * below 4096
 */
static __always_inline bool mt_is_reserved(const void *entry)
{
	return ((unsigned long)entry < MAPLE_RESERVED_RANGE) &&
		xa_is_internal(entry);
}

static __always_inline void mas_set_err(struct ma_state *mas, long err)
{
	mas->node = MA_ERROR(err);
	mas->status = ma_error;
}

static __always_inline bool mas_is_ptr(const struct ma_state *mas)
{
	return mas->status == ma_root;
}

static __always_inline bool mas_is_start(const struct ma_state *mas)
{
	return mas->status == ma_start;
}

static __always_inline bool mas_is_none(const struct ma_state *mas)
{
	return mas->status == ma_none;
}

static __always_inline bool mas_is_paused(const struct ma_state *mas)
{
	return mas->status == ma_pause;
}

static __always_inline bool mas_is_overflow(struct ma_state *mas)
{
	return mas->status == ma_overflow;
}

static inline bool mas_is_underflow(struct ma_state *mas)
{
	return mas->status == ma_underflow;
}

static inline void mas_make_walkable(struct ma_state *mas)
{
	if (!mas_is_active(mas) && !mas_is_start(mas))
		mas->status = ma_start;
}

static __always_inline struct maple_node *mte_to_node(
		const struct maple_enode *entry)
{
	return (struct maple_node *)((unsigned long)entry & ~MAPLE_NODE_MASK);
}

/*
 * mte_to_mat() - Convert a maple encoded node to a maple topiary node.
 * @entry: The maple encoded node
 *
 * Return: a maple topiary pointer
 */
static inline struct maple_topiary *mte_to_mat(const struct maple_enode *entry)
{
	return (struct maple_topiary *)
		((unsigned long)entry & ~MAPLE_NODE_MASK);
}

/*
 * mas_mn() - Get the maple state node.
 * @mas: The maple state
 *
 * Return: the maple node (not encoded - bare pointer).
 */
static inline struct maple_node *mas_mn(const struct ma_state *mas)
{
	return mte_to_node(mas->node);
}

static __always_inline unsigned long
ma_parent(const struct maple_node *node)
{
	return (unsigned long)READ_ONCE(node->parent);
}

static __always_inline void ma_set_parent(struct maple_node *node,
					  unsigned long pval)
{
	WRITE_ONCE(node->parent, ma_parent_ptr(pval));
}

/*
 * mte_set_node_dead() - Set a maple encoded node as dead.
 * @mn: The maple encoded node.
 */
static inline void mte_set_node_dead(struct maple_enode *mn)
{
	struct maple_node *node = mte_to_node(mn);

	ma_set_parent(node, (unsigned long)node);
	smp_wmb(); /* Needed for RCU */
}

/* Bit 1 indicates the root is a node */
#define MAPLE_ROOT_NODE			0x02
/* maple_type stored bit 3-6 */
#define MAPLE_ENODE_TYPE_SHIFT		0x03
/* enode_null indicates a NULL within the node or below. */
#define MAPLE_ENODE_NULL		0x04

static inline struct maple_enode *mt_mk_node(const struct maple_node *node,
					     enum maple_type type)
{
	return (void *)((unsigned long)node |
			((type & MAPLE_NODE_TYPE_MASK) << MAPLE_ENODE_TYPE_SHIFT));
}

static inline void *mte_mk_root(const struct maple_enode *node)
{
	return (void *)((unsigned long)node | MAPLE_ROOT_NODE);
}

static inline void *mte_safe_root(const struct maple_enode *node)
{
	return (void *)((unsigned long)node & ~MAPLE_ROOT_NODE);
}

static inline void *mte_set_null(const struct maple_enode *node)
{
	return (void *)((unsigned long)node | MAPLE_ENODE_NULL);
}

static inline void *mte_clear_null(const struct maple_enode *node)
{
	return (void *)((unsigned long)node & ~MAPLE_ENODE_NULL);
}

static inline bool mte_has_null(const struct maple_enode *node)
{
	return (unsigned long)node & MAPLE_ENODE_NULL;
}

static __always_inline bool ma_is_root(struct maple_node *node)
{
	return (ma_parent(node) & MA_ROOT_PARENT);
}

static __always_inline bool mte_is_root(const struct maple_enode *node)
{
	return ma_is_root(mte_to_node(node));
}

static __always_inline bool mt_is_alloc(struct maple_tree *mt)
{
	return (mt->ma_flags & MT_FLAGS_ALLOC_RANGE);
}

/* mas_range_type() - Internal node type for @mas from mas->tree_type. */
static inline enum maple_type mas_range_type(const struct ma_state *mas)
{
	switch (mas->tree_type) {
	case MAPLE_TYPE_ALLOC:
		return maple_arange_64;
	case MAPLE_TYPE_MARKS:
		return maple_mrange_64;
	default:
		return maple_range_64;
	}
}

/* mas_range_type() for nodes whose pivots fit in 32 bits. */
static inline enum maple_type mas_range_type_32(const struct ma_state *mas)
{
	switch (mas->tree_type) {
	case MAPLE_TYPE_ALLOC:
		return maple_arange_32;
	case MAPLE_TYPE_MARKS:
		return maple_mrange_32;
	default:
		return maple_range_32;
	}
}

/*
 * The Parent Pointer
 * Excluding root, the parent pointer is 256B aligned like all other tree nodes.
 * When storing a 32 or 64 bit values, the offset can fit into 5 bits.  The 16
 * bit values need an extra bit to store the offset.  This extra bit comes from
 * a reuse of the last bit in the node type.  This is possible by using bit 1 to
 * indicate if bit 2 is part of the type or the slot.
 *
 * Node types:
 *  0b??1 = Root
 *  0b?00 = 16 bit nodes
 *  0b010 = 32 bit nodes
 *  0b110 = 64 bit nodes
 *
 * Slot size and alignment
 *  0b??1 : Root
 *  0b?00 : 16 bit values, type in 0-1, slot in 2-7
 *  0b010 : 32 bit values, type in 0-2, slot in 3-7
 *  0b110 : 64 bit values, type in 0-2, slot in 3-7
 */

#define MAPLE_PARENT_ROOT		0x01

#define MAPLE_PARENT_SLOT_SHIFT		0x03
#define MAPLE_PARENT_SLOT_MASK		0xF8

#define MAPLE_PARENT_16B_SLOT_SHIFT	0x02
#define MAPLE_PARENT_16B_SLOT_MASK	0xFC

#define MAPLE_PARENT_RANGE64		0x06
#define MAPLE_PARENT_RANGE32		0x02
#define MAPLE_PARENT_NOT_RANGE16	0x02

/*
 * mte_parent_shift() - Get the parent shift for the slot storage.
 * @parent: The parent pointer cast as an unsigned long
 * Return: The shift into that pointer to the star to of the slot
 */
static inline unsigned long mte_parent_shift(unsigned long parent)
{
	/* Note bit 1 == 0 means 16B */
	if (likely(parent & MAPLE_PARENT_NOT_RANGE16))
		return MAPLE_PARENT_SLOT_SHIFT;

	return MAPLE_PARENT_16B_SLOT_SHIFT;
}

/*
 * mte_parent_slot_mask() - Get the slot mask for the parent.
 * @parent: The parent pointer cast as an unsigned long.
 * Return: The slot mask for that parent.
 */
static inline unsigned long mte_parent_slot_mask(unsigned long parent)
{
	/* Note bit 1 == 0 means 16B */
	if (likely(parent & MAPLE_PARENT_NOT_RANGE16))
		return MAPLE_PARENT_SLOT_MASK;

	return MAPLE_PARENT_16B_SLOT_MASK;
}

static __always_inline
enum maple_type mas_pval_type(const struct ma_state *mas, unsigned long p_type)
{
	if (WARN_ON(p_type & MAPLE_PARENT_ROOT))
		return maple_invalid;

	p_type &= MAPLE_NODE_MASK;
	p_type &= ~mte_parent_slot_mask(p_type);
	switch (p_type) {
	case MAPLE_PARENT_RANGE64: /* or MAPLE_PARENT_ARANGE64 */
		return mas_range_type(mas);
	case MAPLE_PARENT_RANGE32:
		return mas_range_type_32(mas);
	}

	return maple_invalid;
}

static __always_inline unsigned char ma_pval_slot(unsigned long val)
{
	if (unlikely(val & MA_ROOT_PARENT))
		return 0;

	/*
	 * Okay to use MAPLE_PARENT_16B_SLOT_MASK as the last bit will be lost
	 * by shift if the parent shift is MAPLE_PARENT_SLOT_SHIFT
	 */
	return (val & MAPLE_PARENT_16B_SLOT_MASK) >> mte_parent_shift(val);
}

static __always_inline struct maple_node *ma_pval_parent(unsigned long val)
{
	return (void *)(val & ~MAPLE_NODE_MASK);
}

struct ma_parent {
	struct maple_node *node;
	unsigned long pval;
	enum maple_type type;
	unsigned char slot;
};

static __always_inline int
mas_decode_parent(const struct ma_state *mas, const struct maple_node *node,
		  unsigned long pval, struct ma_parent *p)
{
	struct maple_node *parent = ma_pval_parent(pval);

	if (unlikely(parent == node))
		return 1;

	p->type = mas_pval_type(mas, pval);
	if (unlikely(p->type == maple_invalid))
		return 1;

	p->node = parent;
	p->pval = pval;
	p->slot = ma_pval_slot(pval);
	return 0;
}

/*
 * mas_load_parent() - Load @enode's parent word once into @p.
 *
 * Return: false if @enode is the root node.
 */
static __always_inline bool
mas_load_parent(const struct ma_state *mas, const struct maple_enode *enode,
		struct ma_parent *p)
{
	unsigned long pval = ma_parent(mte_to_node(enode));

	p->pval = pval;
	if (pval & MA_ROOT_PARENT)
		return false;

	p->node = ma_pval_parent(pval);
	p->type = mas_pval_type(mas, pval);
	p->slot = ma_pval_slot(pval);
	return true;
}

/*
 * mas_parent_type() - Return the maple_type of the parent from the stored
 * parent type.
 * @mas: The maple state
 * @enode: The maple_enode to extract the parent's enum
 * Return: The node->parent maple_type
 */
static __always_inline
enum maple_type mas_parent_type(struct ma_state *mas, struct maple_enode *enode)
{
	return mas_pval_type(mas, ma_parent(mte_to_node(enode)));
}

/*
 * mte_parent_slot() - get the parent slot of @enode.
 * @enode: The encoded maple node.
 *
 * Return: The slot in the parent node where @enode resides.
 */
static __always_inline
unsigned char mte_parent_slot(const struct maple_enode *enode)
{
	return ma_pval_slot(ma_parent(mte_to_node(enode)));
}

/*
 * mte_parent() - Get the parent of @node.
 * @enode: The encoded maple node.
 *
 * Return: The parent maple node.
 */
static __always_inline
struct maple_node *mte_parent(const struct maple_enode *enode)
{
	return ma_pval_parent(ma_parent(mte_to_node(enode)));
}

/*
 * ma_dead_node() - check if the @enode is dead.
 * @enode: The encoded maple node
 *
 * Return: true if dead, false otherwise.
 */
static __always_inline bool ma_dead_node(const struct maple_node *node)
{
	struct maple_node *parent;

	/* Do not reorder reads from the node prior to the parent check */
	smp_rmb();
	parent = ma_pval_parent(ma_parent(node));
	return (parent == node);
}

/*
 * mte_dead_node() - check if the @enode is dead.
 * @enode: The encoded maple node
 *
 * Return: true if dead, false otherwise.
 */
static __always_inline bool mte_dead_node(const struct maple_enode *enode)
{
	struct maple_node *node;

	node = mte_to_node(enode);
	return ma_dead_node(node);
}

/*
 * The arrays of a node of each type: where each starts, its pivot count and
 * its width.  No array starts at the parent pointer, so 0 is an array the type
 * has not got.  One word, so a layout takes it in a load.
 */
struct ma_type_layout {
	unsigned char slot;
	unsigned char pivot;
	unsigned char gap;
	unsigned char mark;
	unsigned char meta;
	unsigned char pivots;
	bool is32;
	unsigned char type;
};

#define MA_OFFSET(member)	offsetof(struct maple_node, member)
#define MA_TYPE_LAYOUT(t, n, w, ...)					\
	[t] = { .pivots = n, .is32 = (w) == 32, .type = t, __VA_ARGS__ }
#define MA_RANGE_ARRAYS(l)	.slot = MA_OFFSET(l.slot),		\
	.pivot = MA_OFFSET(l.pivot), .meta = MA_OFFSET(l.meta)
#define MA_ARANGE_ARRAYS(l)	MA_RANGE_ARRAYS(l), .gap = MA_OFFSET(l.gap)
#define MA_MRANGE_ARRAYS(l)	MA_RANGE_ARRAYS(l), .mark = MA_OFFSET(l.mark)

static const struct ma_type_layout mt_layouts[] = {
	MA_TYPE_LAYOUT(maple_leaf_64, MAPLE_RANGE64_SLOTS - 1, 64,
		       MA_RANGE_ARRAYS(mr64)),
	MA_TYPE_LAYOUT(maple_range_64, MAPLE_RANGE64_SLOTS - 1, 64,
		       MA_RANGE_ARRAYS(mr64)),
	MA_TYPE_LAYOUT(maple_leaf_32, MAPLE_RANGE32_SLOTS - 1, 32,
		       MA_RANGE_ARRAYS(mr32)),
	MA_TYPE_LAYOUT(maple_range_32, MAPLE_RANGE32_SLOTS - 1, 32,
		       MA_RANGE_ARRAYS(mr32)),
	MA_TYPE_LAYOUT(maple_arange_64, MAPLE_ARANGE64_SLOTS - 1, 64,
		       MA_ARANGE_ARRAYS(ma64)),
	MA_TYPE_LAYOUT(maple_arange_32, MAPLE_ARANGE32_SLOTS - 1, 32,
		       MA_ARANGE_ARRAYS(ma32)),
	MA_TYPE_LAYOUT(maple_mleaf_64, MAPLE_MRANGE64_SLOTS - 1, 64,
		       MA_MRANGE_ARRAYS(mm64)),
	MA_TYPE_LAYOUT(maple_mrange_64, MAPLE_MRANGE64_SLOTS - 1, 64,
		       MA_MRANGE_ARRAYS(mm64)),
	MA_TYPE_LAYOUT(maple_mleaf_32, MAPLE_MRANGE32_SLOTS - 1, 32,
		       MA_MRANGE_ARRAYS(mm32)),
	MA_TYPE_LAYOUT(maple_mrange_32, MAPLE_MRANGE32_SLOTS - 1, 32,
		       MA_MRANGE_ARRAYS(mm32)),
	MA_TYPE_LAYOUT(maple_dense, 0, 64, .slot = MA_OFFSET(dense.slot)),
	MA_TYPE_LAYOUT(maple_mdense, 0, 64, .slot = MA_OFFSET(mdense.slot),
		       .mark = MA_OFFSET(mdense.mark)),
	/* The copy node is only ever a source; its metadata is never read. */
	MA_TYPE_LAYOUT(maple_copy, 3, 64, .slot = MA_OFFSET(cp.slot),
		       .pivot = MA_OFFSET(cp.pivot), .gap = MA_OFFSET(cp.gap),
		       .mark = MA_OFFSET(cp.mark), .meta = MA_OFFSET(mr64.meta)),
};

/*
 * ma_pivots() - Get a pointer to the maple node pivots.
 * @node: the maple node
 * @type: the node type
 *
 * In the event of a dead node, this array may be %NULL
 *
 * Return: A pointer to the maple node pivots
 */
static __always_inline
u64 *ma_pivots(struct maple_node *node, enum maple_type type)
{
	unsigned char off = mt_layouts[type].pivot;

	return (off && !mt_layouts[type].is32) ? (u64 *)((void *)node + off) :
						 NULL;
}

/* ma_pivots32() - Pointer to @node's u32 pivot array, or NULL. */
static __always_inline
u32 *ma_pivots32(struct maple_node *node, enum maple_type type)
{
	unsigned char off = mt_layouts[type].pivot;

	return (off && mt_layouts[type].is32) ? (u32 *)((void *)node + off) :
						NULL;
}

/*
 * ma_gaps() - Get a pointer to the maple node gaps.
 * @node: the maple node
 * @type: the node type
 *
 * Return: A pointer to the maple node gaps
 */
static __always_inline u64 *ma_gaps(struct maple_node *node,
		enum maple_type type)
{
	unsigned char off = mt_layouts[type].gap;

	return (off && !mt_layouts[type].is32) ? (u64 *)((void *)node + off) :
						 NULL;
}

static __always_inline
u32 *ma_gaps32(struct maple_node *node, enum maple_type type)
{
	if (type == maple_arange_32)
		return node->ma32.gap;

	return NULL;
}

/* ma_delta() - Read the delta pivot at @offset of @node. */
static __always_inline
u64 ma_delta(struct maple_node *node, enum maple_type type,
		unsigned char offset)
{
	unsigned char off = mt_layouts[type].pivot;

	if (!off)
		return 0;
	if (mt_layouts[type].is32)
		return READ_ONCE(((u32 *)((void *)node + off))[offset]);
	return READ_ONCE(((u64 *)((void *)node + off))[offset]);
}

static __always_inline
u64 ma_piv_once(struct maple_node *node, enum maple_type type,
		unsigned int offset)
{
	if (node_is_32b(type))
		return READ_ONCE(ma_pivots32(node, type)[offset]);
	return READ_ONCE(ma_pivots(node, type)[offset]);
}

/* ma_pivot() - Return the end index of slot @offset in @node. */
static __always_inline
u64 ma_pivot(struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 min)
{
	return min + ma_delta(node, type, offset);
}

/* ma_gap() - Read the arange gap at @offset of @node width-aware. */
static __always_inline
u64 ma_gap(struct maple_node *node, enum maple_type type,
		unsigned char offset)
{
	unsigned char off = mt_layouts[type].gap;

	if (!off)
		return 0;
	if (mt_layouts[type].is32)
		return ((u32 *)((void *)node + off))[offset];
	return ((u64 *)((void *)node + off))[offset];
}

/*
 * Cached pivot and gap pointers for a node so loops avoid repeated type
 * switches.  Dense leaves have no pivots; slot i covers min + i.
 */
struct ma_pivs {
	u64 min;
	union {
		u64 *p64;
		u32 *p32;
	};
	union {
		u64 *g64;
		u32 *g32;
	};
	bool is32;
	bool dense;
};

static __always_inline
struct ma_pivs ma_pivs_of(struct maple_node *node, enum maple_type type,
		u64 min)
{
	struct ma_pivs p = { .min = min };

	p.dense = ma_is_dense(type);
	p.is32 = node_is_32b(type);
	if (p.is32)
		p.p32 = ma_pivots32(node, type);
	else
		p.p64 = ma_pivots(node, type);

	return p;
}

static __always_inline
void ma_pivs_gaps(struct ma_pivs *p, struct maple_node *node,
		enum maple_type type)
{
	if (p->is32)
		p->g32 = ma_gaps32(node, type);
	else
		p->g64 = ma_gaps(node, type);
}

/* The raw delta pivot of slot @offset (for non-dense nodes). */
static __always_inline
u64 ma_pivs_delta(const struct ma_pivs *p, unsigned char offset)
{
	if (p->is32)
		return p->p32[offset];
	return p->p64[offset];
}

/* The last index of slot @offset. */
static __always_inline
u64 ma_pivs_last(const struct ma_pivs *p, unsigned char offset)
{
	if (p->dense)
		return p->min + offset;
	if (p->is32)
		return p->min + READ_ONCE(p->p32[offset]);
	return p->min + READ_ONCE(p->p64[offset]);
}

/* The first index of slot @offset. */
static __always_inline
u64 ma_pivs_first(const struct ma_pivs *p, unsigned char offset)
{
	if (likely(offset))
		return ma_pivs_last(p, offset - 1) + 1;
	return p->min;
}

/* The gap of slot @offset of an allocation node. */
static __always_inline
u64 ma_pivs_gap(const struct ma_pivs *p, unsigned char offset)
{
	if (p->is32)
		return p->g32[offset];
	return p->g64[offset];
}

/*
 * 32-bit nodes cannot hold deltas or gaps above U32_MAX, and pivots cannot fall
 * below the node minimum.
 */
#if defined(CONFIG_DEBUG_MAPLE_TREE)
#define ma_warn_narrow(type, val) \
	WARN_ON_ONCE(node_is_32b(type) && (val) > U32_MAX)
#define ma_warn_pivot(type, min, val) \
	WARN_ON_ONCE((val) < (min) || \
		     (node_is_32b(type) && (val) - (min) > U32_MAX))
#else
#define ma_warn_narrow(type, val) \
	do { (void)(type); (void)(val); } while (0)
#define ma_warn_pivot(type, min, val) \
	do { (void)(type); (void)(min); (void)(val); } while (0)
#endif

/* ma_set_gap() - Write the arange gap at @offset of @node width-aware. */
static inline
void ma_set_gap(struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 val)
{
	unsigned char off = mt_layouts[type].gap;

	ma_warn_narrow(type, val);
	if (!off)
		return;
	if (mt_layouts[type].is32)
		((u32 *)((void *)node + off))[offset] = (u32)val;
	else
		((u64 *)((void *)node + off))[offset] = val;
}

/* ma_set_pivot() - Store @val as a delta from @min at @offset. */
static inline
void ma_set_pivot(struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 min, u64 val)
{
	u64 delta = val - min;
	unsigned char off = mt_layouts[type].pivot;

	ma_warn_pivot(type, min, val);
	if (!off)
		return;
	if (mt_layouts[type].is32)
		((u32 *)((void *)node + off))[offset] = (u32)delta;
	else
		((u64 *)((void *)node + off))[offset] = delta;
}

static inline u8 *ma_marks(struct maple_node *node, enum maple_type type)
{
	unsigned char off = mt_layouts[type].mark;

	return off ? (u8 *)((void *)node + off) : NULL;
}

static inline bool ma_mark_test(u8 *marks, enum maple_type type,
		unsigned char slot, uint8_t mark)
{
	if (slot >= mt_slots[type])
		return false;

	return READ_ONCE(marks[slot]) & BIT(mark);
}

static inline void ma_mark_set(u8 *marks, enum maple_type type,
		unsigned char slot, uint8_t mark)
{
	if (slot >= mt_slots[type])
		return;

	WRITE_ONCE(marks[slot], READ_ONCE(marks[slot]) | BIT(mark));
}

static inline void ma_mark_clear(u8 *marks, enum maple_type type,
		unsigned char slot, uint8_t mark)
{
	if (slot >= mt_slots[type])
		return;

	WRITE_ONCE(marks[slot], READ_ONCE(marks[slot]) & ~BIT(mark));
}

static inline void ma_mark_clear_slots(u8 *marks, unsigned char start,
		unsigned char count)
{
	memset(marks + start, 0, count * sizeof(u8));
}

/* ma_marks_for_parent() - OR of every mark in @node. */
static inline u8 ma_marks_for_parent(struct maple_node *node,
		enum maple_type type)
{
	u8 *marks = ma_marks(node, type);
	u8 pmarks = 0;
	unsigned char i;

	for (i = 0; i < mt_slots[type]; i++)
		pmarks |= READ_ONCE(marks[i]);

	return pmarks;
}

/* ma_marks_union() - OR marks across slots [@start, @end]. */
static inline u8 ma_marks_union(u8 *marks, unsigned char start,
		unsigned char end)
{
	u8 ret = 0;

	while (start <= end)
		ret |= READ_ONCE(marks[start++]);

	return ret;
}

/*
 * mas_safe_pivot() - get the pivot at @piv or mas->max.
 * @mas: The maple state
 * @node: The maple node
 * @type: The maple node type
 * @piv: The pivot to fetch
 *
 * Return: The pivot at @piv within the limit of the node's pivots, @mas->max
 * otherwise.
 */
static __always_inline
u64 mas_safe_pivot(const struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char piv)
{
	if (piv >= mt_pivots[type])
		return mas->max;

	return ma_pivot(node, type, piv, mas->min);
}

/*
 * mas_safe_min() - Return the minimum for a given offset.
 * @mas: The maple state
 * @node: The maple node
 * @type: The maple node type
 * @offset: The offset into the pivot array
 *
 * Return: The minimum range value that is contained in @offset.
 */
static __always_inline
u64 mas_safe_min(struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset)
{
	if (likely(offset))
		return ma_pivot(node, type, offset - 1, mas->min) + 1;

	return mas->min;
}

/* mas_leaf_pivot() - Return the end index of @offset in a leaf. */
static __always_inline
u64 mas_leaf_pivot(const struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset)
{
	switch (type) {
	case maple_dense:
	case maple_mdense:
		return mas->min + offset;
	default:
		return ma_pivot(node, type, offset, mas->min);
	}
}

/* mas_leaf_min() - The first index of @offset in a leaf that may be dense. */
static __always_inline
u64 mas_leaf_min(const struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset)
{
	if (likely(offset))
		return mas_leaf_pivot(mas, node, type, offset - 1) + 1;

	return mas->min;
}

/*
 * mte_set_pivot() - Set a pivot to a value in an encoded maple node.
 * @mn: The encoded maple node
 * @mt: The maple tree
 * @piv: The pivot offset
 * @min: The node minimum
 * @val: The value of the pivot
 */
static inline void mte_set_pivot(struct maple_enode *mn, struct maple_tree *mt,
				unsigned char piv, u64 min, u64 val)
{
	enum maple_type type = mt_node_type(mt, mn);

	BUG_ON(piv >= mt_pivots[type]);
	ma_set_pivot(mte_to_node(mn), type, piv, min, val);
}

/*
 * ma_slots() - Get a pointer to the maple node slots.
 * @mn: The maple node
 * @mt: The maple node type
 *
 * Return: A pointer to the maple node slots
 */
static __always_inline
void __rcu **ma_slots(struct maple_node *mn, enum maple_type mt)
{
	unsigned char off = mt_layouts[mt].slot;

	return off ? (void __rcu **)((void *)mn + off) : NULL;
}

static inline bool mt_write_locked(const struct maple_tree *mt)
{
	return mt_external_lock(mt) ? mt_write_lock_is_held(mt) :
		lockdep_is_held(&mt->ma_lock);
}

static __always_inline bool mt_locked(const struct maple_tree *mt)
{
	return mt_external_lock(mt) ? mt_lock_is_held(mt) :
		lockdep_is_held(&mt->ma_lock);
}

static __always_inline void *mt_slot(const struct maple_tree *mt,
		void __rcu **slots, unsigned char offset)
{
	return rcu_dereference_check(slots[offset], mt_locked(mt));
}

static __always_inline void *mt_slot_locked(struct maple_tree *mt,
		void __rcu **slots, unsigned char offset)
{
	return rcu_dereference_protected(slots[offset], mt_write_locked(mt));
}
/*
 * mas_slot_locked() - Get the slot value when holding the maple tree lock.
 * @mas: The maple state
 * @slots: The pointer to the slots
 * @offset: The offset into the slots array to fetch
 *
 * Return: The entry stored in @slots at the @offset.
 */
static __always_inline void *mas_slot_locked(struct ma_state *mas,
		void __rcu **slots, unsigned char offset)
{
	return mt_slot_locked(mas->tree, slots, offset);
}

/*
 * mas_slot() - Get the slot value when not holding the maple tree lock.
 * @mas: The maple state
 * @slots: The pointer to the slots
 * @offset: The offset into the slots array to fetch
 *
 * Return: The entry stored in @slots at the @offset
 */
static __always_inline void *mas_slot(struct ma_state *mas, void __rcu **slots,
		unsigned char offset)
{
	return mt_slot(mas->tree, slots, offset);
}

/*
 * mas_root() - Get the maple tree root.
 * @mas: The maple state.
 *
 * Return: The pointer to the root of the tree
 */
static __always_inline void *mas_root(struct ma_state *mas)
{
	return rcu_dereference_check(mas->tree->ma_root, mt_locked(mas->tree));
}

static inline void *mt_root_locked(struct maple_tree *mt)
{
	return rcu_dereference_protected(mt->ma_root, mt_write_locked(mt));
}

/*
 * mas_root_locked() - Get the maple tree root when holding the maple tree lock.
 * @mas: The maple state.
 *
 * Return: The pointer to the root of the tree
 */
static inline void *mas_root_locked(struct ma_state *mas)
{
	return mt_root_locked(mas->tree);
}

static __always_inline
struct maple_metadata *ma_meta(struct maple_node *mn, enum maple_type mt)
{
	return (struct maple_metadata *)((void *)mn + mt_layouts[mt].meta);
}

#ifdef CONFIG_64BIT
/*
 * Mirror of maple_metadata::seq_mod so (seq, mod_start) are read and written in
 * one 32-bit access; prevents a reader from pairing a new seq with a stale,
 * larger mod_start from an earlier write.
 */
union ma_seq_mod {
	struct {
		u16 seq;
		unsigned char mod_start;
		unsigned char seq_pad;
	};
	u32 word;
};
static_assert(sizeof(union ma_seq_mod) == sizeof(u32));
static_assert(offsetof(struct maple_metadata, seq) ==
	      offsetof(struct maple_metadata, seq_mod));
static_assert(offsetof(struct maple_metadata, mod_start) ==
	      offsetof(struct maple_metadata, seq_mod) +
	      offsetof(union ma_seq_mod, mod_start));

static __always_inline union ma_seq_mod
ma_seq_read_mod(const struct maple_metadata *meta)
{
	return (union ma_seq_mod) { .word = READ_ONCE(meta->seq_mod) };
}

static __always_inline void
ma_seq_write_mod(struct maple_metadata *meta, u16 seq, unsigned char mod_start)
{
	union ma_seq_mod sm = {
		.seq = seq,
		.mod_start = mod_start,
	};

	WRITE_ONCE(meta->seq_mod, sm.word);
}
#else
static __always_inline void
ma_seq_write_mod(struct maple_metadata *meta, u16 seq,
		 unsigned char mod_start)
{
	WRITE_ONCE(meta->seq, seq);
}
#endif

/*
 * ma_leaf_has_seq() - True if a non-dense leaf carries a live meta.seq.
 *
 * pivots[count - 1] == ~0 guarantees slot[count] holds metadata rather than
 * a user pointer; in-place RCU edits stay below count - 1.
 * Disabled on PREEMPT_RT so preemptible writers never stall higher-priority
 * readers with seq & 1 spinning or local_irq_save() windows.
 */
static __always_inline bool ma_leaf_has_seq(struct maple_node *node,
		enum maple_type type)
{
	unsigned int last;

	if (IS_ENABLED(CONFIG_PREEMPT_RT) || ma_is_dense(type))
		return false;

	last = mt_pivots[type] - 1;
	if (node_is_32b(type))
		return READ_ONCE(ma_pivots32(node, type)[last]) == U32_MAX;
	return READ_ONCE(ma_pivots(node, type)[last]) == U64_MAX;
}

static __always_inline bool ma_state_has_seq(const struct ma_state *mas,
		enum maple_type type)
{
	return !IS_ENABLED(CONFIG_PREEMPT_RT) && !ma_is_dense(type) &&
	       mas->seq != MA_SEQ_NONE;
}

/* Flag a live leaf as contended so the next write replaces it via RCU. */
static noinline void ma_seq_collide(struct maple_node *node,
		enum maple_type type)
{
	struct maple_metadata *meta = ma_meta(node, type);

	if (!READ_ONCE(meta->collide) && !ma_dead_node(node))
		WRITE_ONCE(meta->collide, 1);
}

struct ma_seq_guard {
	unsigned long flags;
	struct maple_metadata *meta;
	u16 seq;
};

static __always_inline struct ma_seq_guard
ma_seq_write_begin(struct maple_metadata *meta, unsigned char mod_start)
{
	struct ma_seq_guard g = { };

	if (IS_ENABLED(CONFIG_PREEMPT_RT))
		return g;

	g.meta = meta;
	g.seq = READ_ONCE(meta->seq);
	local_irq_save(g.flags);
	ma_seq_write_mod(meta, g.seq + 1, mod_start);
	smp_wmb();
	return g;
}

static __always_inline void
ma_seq_write_end(struct ma_state *mas, struct ma_seq_guard g)
{
	if (IS_ENABLED(CONFIG_PREEMPT_RT))
		return;

	smp_wmb();
	WRITE_ONCE(g.meta->seq, g.seq + 2);
	mas->seq = g.seq + 2;
	local_irq_restore(g.flags);
}

static noinline void mas_leaf_set_seq(struct ma_state *mas,
				      struct maple_node *node,
				      enum maple_type type)
{
	mas->seq = ma_leaf_has_seq(node, type) ?
		   READ_ONCE(ma_meta(node, type)->seq) : MA_SEQ_NONE;
}

static noinline void ma_leaf_reset_seq(struct maple_node *node,
				       enum maple_type type)
{
	if (ma_leaf_has_seq(node, type)) {
		struct maple_metadata *meta = ma_meta(node, type);

		meta->seq_mod = 0;
		meta->collide = 0;
	}
}

/*
 * ma_set_meta() - Set the metadata information of a node.
 * @mn: The maple node
 * @mt: The maple node type
 * @offset: The offset of the highest sub-gap in this node.
 * @end: The end of the data in this node.
 */
static inline void ma_set_meta(struct maple_node *mn, enum maple_type mt,
			       unsigned char offset, unsigned char end)
{
	struct maple_metadata *meta = ma_meta(mn, mt);

	*meta = (struct maple_metadata) {
		.gap = offset,
		.end = end,
	}; /* implicit clearing the padding */
}

/*
 * ma_meta_end() - Get the data end of a node from the metadata
 * @mn: The maple node
 * @mt: The maple node type
 */
static __always_inline unsigned char ma_meta_end(struct maple_node *mn,
		enum maple_type mt)
{
	struct maple_metadata *meta = ma_meta(mn, mt);

	return READ_ONCE(meta->end);
}

/*
 * ma_meta_gap() - Get the largest gap location of a node from the metadata
 * @mn: The maple node
 * @mt: The maple node type
 */
static __always_inline unsigned char ma_meta_gap(struct maple_node *mn,
		enum maple_type mt)
{
	return ma_meta(mn, mt)->gap;
}

/*
 * ma_set_meta_gap() - Set the largest gap location in a nodes metadata
 * @mn: The maple node
 * @mt: The maple node type
 * @offset: The location of the largest gap.
 */
static inline void ma_set_meta_gap(struct maple_node *mn, enum maple_type mt,
				   unsigned char offset)
{

	struct maple_metadata *meta = ma_meta(mn, mt);

	meta->gap = offset;
}

/*
 * Resolved node layout and range for copy/clear paths to avoid per-element
 * type switches.
 */
struct ma_layout {
	struct maple_node *node;
	u64 min;
	u64 max;
	struct ma_type_layout t;
};

static __always_inline
void ma_layout_of(struct ma_layout *l, struct maple_node *node,
		enum maple_type type)
{
	l->node = node;
	l->t = mt_layouts[type];
}

static __always_inline void __rcu **ma_layout_slots(const struct ma_layout *l)
{
	return (void __rcu **)((void *)l->node + l->t.slot);
}

static __always_inline u64 *ma_layout_p64(const struct ma_layout *l)
{
	return (void *)l->node + l->t.pivot;
}

static __always_inline u32 *ma_layout_p32(const struct ma_layout *l)
{
	return (void *)l->node + l->t.pivot;
}

static __always_inline u64 *ma_layout_g64(const struct ma_layout *l)
{
	return (void *)l->node + l->t.gap;
}

static __always_inline u32 *ma_layout_g32(const struct ma_layout *l)
{
	return (void *)l->node + l->t.gap;
}

static __always_inline u8 *ma_layout_marks(const struct ma_layout *l)
{
	return (void *)l->node + l->t.mark;
}

static __always_inline
struct maple_metadata *ma_layout_meta(const struct ma_layout *l)
{
	return (void *)l->node + l->t.meta;
}

/* The last index of slot @offset of a node laid out as @l. */
static __always_inline
u64 ma_layout_pivot(const struct ma_layout *l, unsigned char offset)
{
	if (l->t.is32)
		return l->min + ma_layout_p32(l)[offset];
	return l->min + ma_layout_p64(l)[offset];
}

/* Set pivot @offset of a node laid out as @l to @val. */
static __always_inline
void ma_layout_set_pivot(const struct ma_layout *l, unsigned char offset,
		u64 val)
{
	ma_warn_pivot(l->t.type, l->min, val);
	if (l->t.is32)
		ma_layout_p32(l)[offset] = val - l->min;
	else
		ma_layout_p64(l)[offset] = val - l->min;
}

/* The gap of slot @offset of an allocation node laid out as @l. */
static __always_inline
u64 ma_layout_gap(const struct ma_layout *l, unsigned char offset)
{
	if (l->t.is32)
		return ma_layout_g32(l)[offset];
	return ma_layout_g64(l)[offset];
}

/* Set the gap of slot @offset of an allocation node laid out as @l to @gap. */
static __always_inline
void ma_layout_set_gap(const struct ma_layout *l, unsigned char offset, u64 gap)
{
	ma_warn_narrow(l->t.type, gap);
	if (l->t.is32)
		ma_layout_g32(l)[offset] = gap;
	else
		ma_layout_g64(l)[offset] = gap;
}

/* ma_set_meta() on a layout. */
static __always_inline
void ma_layout_set_meta(const struct ma_layout *l, unsigned char gap,
		unsigned char end)
{
	*ma_layout_meta(l) = (struct maple_metadata) {
		.gap = gap,
		.end = end,
	}; /* implicit clearing the padding */
}

/*
 * mas_set_parent_slots() - Bulk operation to set many slot parent pointers
 * @mas: The maple state
 * @parent: The encoded maple node that is the parent of @enode.
 * @slot: The slot that of the @enode.
 * @start_slot: The offset into @slot
 * @count: The number of slots to set (eg: exclusive)
 */
static inline
void mas_set_parent_slots(struct ma_state *mas, struct maple_enode *parent,
	void __rcu **slots, unsigned char start_slot, unsigned char count)
{
	unsigned long val;
	unsigned long shift;
	unsigned long type;
	enum maple_type p_type = mas_node_type(mas, parent);
	unsigned char i;

	MAS_BUG_ON(mas, !ma_is_parent(p_type));
	shift = MAPLE_PARENT_SLOT_SHIFT;
	if (node_is_32b(p_type))
		type = MAPLE_PARENT_RANGE32;
	else
		type = MAPLE_PARENT_RANGE64;

	val = (unsigned long)parent;
	val &= ~MAPLE_NODE_MASK;

	for (i = 0; i < count; i++) {
		unsigned long pval = val | ((start_slot + i) << shift) | type;
		struct maple_enode *child;

		child = mt_slot_locked(mas->tree, slots, i);
		ma_set_parent(mte_to_node(child), pval);
	}
}

/*
 * mat_add() - Add a @dead_enode to the ma_topiary of a list of dead nodes.
 * @mat: the ma_topiary, a linked list of dead nodes.
 * @dead_enode: the node to be marked as dead and added to the tail of the list
 *
 * Add the @dead_enode to the linked list in @mat.
 */
static inline void mat_add(struct ma_topiary *mat,
			   struct maple_enode *dead_enode)
{
	mte_set_node_dead(dead_enode);
	mte_to_mat(dead_enode)->next = NULL;
	if (!mat->tail) {
		mat->tail = mat->head = dead_enode;
		return;
	}

	mte_to_mat(mat->tail)->next = dead_enode;
	mat->tail = dead_enode;
}

static void mt_free_walk(struct rcu_head *head);
static void mt_destroy_walk(struct maple_enode *enode, struct maple_tree *mt,
			    bool free);
/*
 * mas_mat_destroy() - Free all nodes and subtrees in a dead list.
 * @mas: the maple state
 * @mat: the ma_topiary linked list of dead nodes to free.
 *
 * Destroy walk a dead list.
 */
static void mas_mat_destroy(struct ma_state *mas, struct ma_topiary *mat)
{
	struct maple_enode *next;
	struct maple_node *node;
	bool in_rcu = mt_in_rcu(mas->tree);

	while (mat->head) {
		next = mte_to_mat(mat->head)->next;
		node = mte_to_node(mat->head);
		mt_destroy_walk(mat->head, mas->tree, !in_rcu);
		if (in_rcu)
			call_rcu(&node->rcu, mt_free_walk);
		mat->head = next;
	}
}

/*
 * mas_descend() - Descend into the slot stored in the ma_state.
 * @mas: the maple state.
 *
 * Note: Not RCU safe, only use in write side or debug code.
 */
static __always_inline void mas_descend(struct ma_state *mas)
{
	enum maple_type type;
	struct maple_node *node;
	void __rcu **slots;
	u64 min = mas->min;

	node = mas_mn(mas);
	type = mas_node_type(mas, mas->node);
	slots = ma_slots(node, type);

	/* Both pivots are deltas from this node's minimum. */
	if (mas->offset)
		min = ma_pivot(node, type, mas->offset - 1, mas->min) + 1;
	mas->max = mas_safe_pivot(mas, node, type, mas->offset);
	mas->min = min;
	mas->node = mas_slot(mas, slots, mas->offset);
}

/* A tree of 32b has nothing above U32_MAX until it is promoted. */
static inline bool mas_above_ceiling(struct ma_state *mas, u64 index)
{
	return index > mas_tree_max(mas);
}

static __always_inline u64
ma_node_delta(struct maple_node *node, enum maple_type mt, unsigned char off)
{
	BUILD_BUG_ON(offsetof(struct maple_mrange_32, pivot) !=
		     offsetof(struct maple_range_32, pivot));
	BUILD_BUG_ON(offsetof(struct maple_arange_32, pivot) !=
		     offsetof(struct maple_range_32, pivot));
	BUILD_BUG_ON(offsetof(struct maple_mrange_64, pivot) !=
		     offsetof(struct maple_range_64, pivot));
	BUILD_BUG_ON(offsetof(struct maple_arange_64, pivot) !=
		     offsetof(struct maple_range_64, pivot));

	if (node_is_32b(mt))
		return READ_ONCE(node->mr32.pivot[off]);
	return READ_ONCE(node->mr64.pivot[off]);
}

/*
 * mas_ascend() - Walk up a level of the tree.
 * @mas: The maple state
 *
 * Sets the @mas->max and @mas->min for the parent node of mas->node.  The
 * parent's minimum is the child's less the pivot before the child's slot;
 * the max may take several levels of walking up to find, each level's
 * minimum following from the one below the same way.
 * May find a dead node which will cause a premature return.
 * Return: 1 on dead node, 0 otherwise
 */
static int mas_ascend(struct ma_state *mas)
{
	struct maple_node *a_node; /* ancestor node. */
	struct maple_node *p_node; /* parent node. */
	struct ma_parent p;
	unsigned long pval;
	u64 min, max, a_min;

	a_node = mas_mn(mas);
	pval = ma_parent(a_node);
	if (pval & MA_ROOT_PARENT) {
		mas->offset = 0;
		return 0;
	}

	if (unlikely(mas_decode_parent(mas, a_node, pval, &p)))
		return 1;

	p_node = p.node;
	mas->offset = p.slot;
	mas->node = mt_mk_node(p_node, p.type);
	max = mas_tree_max(mas);

	min = mas->min;
	if (mas->offset)
		min -= ma_node_delta(p_node, p.type, mas->offset - 1) + 1;

	/* Pairs with smp_wmb() in mte_set_node_dead(). */
	smp_rmb();
	pval = ma_parent(p_node);
	if (unlikely(ma_pval_parent(pval) == p_node))
		return 1;

	if (pval & MA_ROOT_PARENT) {
		min = 0;
		goto done;
	}

	/* The right-most spine ends at the ceiling. */
	if (mas->max == max)
		goto done;

	/* Walk up to the first ancestor that stores the parent's max. */
	a_min = min;
	a_node = p_node;
	for (;;) {
		if (unlikely(mas_decode_parent(mas, a_node, pval, &p)))
			return 1;

		a_node = p.node;
		if (p.slot)
			a_min -= ma_node_delta(a_node, p.type, p.slot - 1) + 1;

		if (p.slot < mt_pivots[p.type])
			max = a_min + ma_node_delta(a_node, p.type, p.slot);

		/* Pairs with smp_wmb() in mte_set_node_dead(). */
		smp_rmb();
		pval = ma_parent(a_node);
		if (unlikely(ma_pval_parent(pval) == a_node))
			return 1;

		if (p.slot < mt_pivots[p.type] || (pval & MA_ROOT_PARENT))
			break;
	}

done:
	if (unlikely(mas_above_ceiling(mas, max) ||
		     (!mas->root_64b && !node_is_32b(mte_base_type(mas->node)))))
		return 1;
	mas->max = max;
	mas->min = min;
	return 0;
}

/*
 * mas_pop_node() - Get a previously allocated maple node from the maple state.
 * @mas: The maple state
 *
 * Return: A pointer to a maple node.
 */
static __always_inline struct maple_node *mas_pop_node(struct ma_state *mas)
{
	struct maple_node *ret;

	if (mas->alloc) {
		ret = mas->alloc;
		mas->alloc = NULL;
		goto out;
	}

	if (WARN_ON_ONCE(!mas->sheaf))
		return NULL;

	ret = kmem_cache_alloc_from_sheaf(maple_node_cache, GFP_NOWAIT, mas->sheaf);

out:
	return ret;
}

static noinline void mas_alloc_sheaf(struct ma_state *mas, gfp_t gfp)
{
	if (unlikely(mas->alloc)) {
		kfree(mas->alloc);
		mas->alloc = NULL;
	}

	if (mas->sheaf) {
		unsigned long refill;

		refill = mas->node_request;
		if (kmem_cache_sheaf_size(mas->sheaf) >= refill) {
			mas->node_request = 0;
			return;
		}

		if (mt_refill_sheaf(gfp, &mas->sheaf, refill))
			goto error;

		mas->node_request = 0;
		return;
	}

	mas->sheaf = mt_get_sheaf(gfp, mas->node_request);
	if (likely(mas->sheaf)) {
		mas->node_request = 0;
		return;
	}

error:
	mas_set_err(mas, -ENOMEM);
}

/*
 * mas_alloc_nodes() - Allocate nodes into a maple state
 * @mas: The maple state
 * @gfp: The GFP Flags
 */
static inline void mas_alloc_nodes(struct ma_state *mas, gfp_t gfp)
{
	if (!mas->node_request)
		return;

	if (likely(mas->node_request == 1 && !mas->sheaf)) {
		if (!mas->alloc) {
			mas->alloc = mt_alloc_one(gfp);
			if (unlikely(!mas->alloc)) {
				mas_set_err(mas, -ENOMEM);
				return;
			}
		}

		mas->node_request = 0;
		return;
	}

	mas_alloc_sheaf(mas, gfp);
}

static inline void mas_empty_nodes(struct ma_state *mas)
{
	mas->node_request = 0;
	if (mas->sheaf) {
		mt_return_sheaf(mas->sheaf);
		mas->sheaf = NULL;
	}

	if (mas->alloc) {
		kfree(mas->alloc);
		mas->alloc = NULL;
	}
}

/*
 * mas_free() - Free an encoded maple node
 * @mas: The maple state
 * @used: The encoded maple node to free.
 *
 * Uses rcu free if necessary, pushes @used back on the maple state allocations
 * otherwise.
 */
static inline void mas_free(struct ma_state *mas, struct maple_enode *used)
{
	ma_free_rcu(mte_to_node(used));
}

#ifdef CONFIG_LOCKDEP
static struct lockdep_map *mas_lockdep_map(struct ma_state *mas)
{
	struct maple_tree *mt = mas->tree;

	if (mt_external_lock(mt))
		return mt->ma_external_lock;

	return &(mt->ma_lock).dep_map;
}

#endif

static void mas_lock_check(struct ma_state *mas)
{
#ifdef CONFIG_LOCKDEP
	struct lockdep_map *map;
	u32 seq;

	if (!mas_is_active(mas))
		return;

#ifdef CONFIG_RCU_STRICT_GRACE_PERIOD
	if (!mt_locked(mas->tree)) {
		if (mt_in_rcu(mas->tree))
			WARN_ON_ONCE(poll_state_synchronize_rcu(mas->rcu_gp));
	}
#endif /* CONFIG_RCU_STRICT_GRACE_PERIOD */

	map = mas_lockdep_map(mas);
	if (!map)
		return;

	seq = lock_sequence(map);
	if (seq != U32_MAX && mas->ld_seq != U32_MAX)
		WARN_ON_ONCE(mas->ld_seq != seq);
#endif /* CONFIG_LOCKDEP */

}

static void mas_init_lock_check(struct ma_state *mas)
{
#ifdef CONFIG_LOCKDEP
	struct lockdep_map *map;
#ifdef CONFIG_RCU_STRICT_GRACE_PERIOD
	if (!mt_locked(mas->tree)) {
		if (mt_in_rcu(mas->tree))
			mas->rcu_gp = get_state_synchronize_rcu();
		return;
	}
#endif /* CONFIG_RCU_STRICT_GRACE_PERIOD */

	map = mas_lockdep_map(mas);
	if (map) /* Update regardless of lock state */
		mas->ld_seq = lock_sequence(map);
#endif /* CONFIG_LOCKDEP */

}

static void mas_may_init_lock_check(struct ma_state *mas)
{
#ifdef CONFIG_LOCKDEP
#ifdef CONFIG_RCU_STRICT_GRACE_PERIOD
	if (mas_is_start(mas) || mas_is_paused(mas)) {
		mas_init_lock_check(mas);
		return;
	}
#endif /* CONFIG_RCU_STRICT_GRACE_PERIOD */
	mas_lock_check(mas);
#endif /* CONFIG_LOCKDEP */
}

/*
 * mas_start() - Sets up maple state for operations.
 * @mas: The maple state.
 *
 * If mas->status == ma_start, then set the min, max and depth to
 * defaults.
 *
 * Return:
 * - If mas->node is an error or not mas_start, return NULL.
 * - If it's an empty tree:     NULL & mas->status == ma_none
 * - If it's a single entry:    The entry & mas->status == ma_root
 * - If it's a tree:            NULL & mas->status == ma_active
 */
static inline struct maple_enode *mas_start(struct ma_state *mas)
{
	if (likely(mas_is_start(mas))) {
		struct maple_enode *root;

		mas_init_lock_check(mas);
		mas->tree_type = mt_tree_type(mas->tree);

retry:
		root = mas_root(mas);
		/* Tree with nodes */
		if (likely(xa_is_node(root))) {
			bool root_64b;

			root = mte_safe_root(root);
			root_64b = !node_is_32b(mte_base_type(root));
			if (unlikely(mte_dead_node(root)))
				goto retry;

			mas->min = 0;
			mas->depth = 0;
			mas->status = ma_active;
			mas->node = root;
			mas->offset = 0;
			mas->root_64b = root_64b;
			mas->max = root_64b ? U64_MAX : U32_MAX;
			return NULL;
		}

		mas->min = 0;
		/* No root yet, so no 32-bit ceiling to honour. */
		mas->root_64b = true;
		mas->max = U64_MAX;
		mas->depth = 0;
		mas->node = NULL;
		/* empty tree */
		if (unlikely(!root)) {
			mas->status = ma_none;
			mas->offset = MAPLE_NODE_SLOTS;
			return NULL;
		}

		/* Single entry tree */
		mas->status = ma_root;
		mas->offset = MAPLE_NODE_SLOTS;

		/* Single entry tree. */
		if (mas->index > 0)
			return NULL;

		return root;
	}

	return NULL;
}

/*
 * mas_start_wr() - Sets up maple state for write operations.
 * @mas: The maple state.
 *
 * If mas->status == ma_start, then set the min, max and depth to
 * defaults.
 *
 * Return:
 * - If mas->node is an error or not mas_start, return NULL.
 * - If it's an empty tree:     NULL & mas->status == ma_none
 * - If it's a single entry:    The entry & mas->status == ma_root
 * - If it's a tree:            NULL & mas->status == ma_active
 */
static inline struct maple_enode *mas_start_wr(struct ma_state *mas)
{
	if (likely(mas_is_start(mas))) {
		struct maple_enode *root;

		mas_init_lock_check(mas);
		mas->min = 0;
		mas->tree_type = mt_tree_type(mas->tree);
		mas->depth = 0;
		root = mas_root(mas);
		if (likely(xa_is_node(root))) {
			bool root_64b;

			root = mte_safe_root(root);
			root_64b = !node_is_32b(mte_base_type(root));
			mas->status = ma_active;
			mas->node = root;
			mas->offset = 0;
			mas->root_64b = root_64b;
			mas->max = root_64b ? U64_MAX : U32_MAX;
			return NULL;
		}

		/* No root yet, so no 32-bit ceiling to honour. */
		mas->root_64b = true;
		mas->max = U64_MAX;
		mas->node = NULL;
		if (unlikely(!root)) {
			mas->status = ma_none;
			mas->offset = MAPLE_NODE_SLOTS;
			return NULL;
		}

		mas->status = ma_root;
		mas->offset = MAPLE_NODE_SLOTS;

		if (mas->index > 0)
			return NULL;

		return root;
	}

	return NULL;
}

/*
 * ma_data_end64() - Find the end of the data in a node.
 * @node: The maple node
 * @type: The maple node type
 * @pivots: The array of pivots in the node
 * @span: The maximum value in the node, as a delta from its minimum
 *
 * A full node's last pivot is below its span, the implied last slot holding
 * the rest; any other node ends at the span, on its last entry's pivot or an
 * unused one, and its metadata holds the end.
 * Return: The zero indexed last slot with data (may be null).
 */
static __always_inline
unsigned char ma_data_end64(struct maple_node *node,
		enum maple_type type, u64 *pivots, u64 span)
{
	if (!pivots)
		return 0;

	if (type == maple_arange_64)
		return ma_meta_end(node, type);

	if (READ_ONCE(pivots[mt_pivots[type] - 1]) < span)
		return mt_pivots[type];

	return ma_meta_end(node, type);
}

static __always_inline
unsigned char ma_data_end32(struct maple_node *node,
		enum maple_type type, u32 *pivots, u32 span)
{
	if (!pivots)
		return 0;

	if (type == maple_arange_32)
		return ma_meta_end(node, type);

	/* A full node's last pivot is strictly below its span. */
	if (READ_ONCE(pivots[mt_pivots[type] - 1]) < span)
		return mt_pivots[type];

	return ma_meta_end(node, type);
}
/* ma_data_end() - Width-aware data end for @node, from its range. */
static __always_inline
unsigned char ma_data_end(struct maple_node *node, enum maple_type type,
		u64 min, u64 max)
{
	if (node_is_32b(type))
		return ma_data_end32(node, type, ma_pivots32(node, type),
				     max - min);

	return ma_data_end64(node, type, ma_pivots(node, type), max - min);
}

/*
 * mas_data_end() - Find the end of the data (slot).
 * @mas: the maple state
 *
 * This method is optimized to check the metadata of a node if the node type
 * supports data end metadata.
 *
 * Return: The zero indexed last slot with data (may be null).
 */
static __always_inline unsigned char mas_data_end(struct ma_state *mas)
{
	enum maple_type type = mas_node_type(mas, mas->node);
	struct maple_node *node = mas_mn(mas);

	if (unlikely(ma_is_dense(type)))
		return mas->max - mas->min;

	return ma_data_end(node, type, mas->min, mas->max);
}

/*
 * mas_wr_start() - Sanitize write state heights and start a write walk.
 * @wr_mas: The maple write state
 */
static inline void mas_wr_start(struct ma_wr_state *wr_mas)
{
	wr_mas->content = mas_start_wr(wr_mas->mas);
	wr_mas->sufficient_height = 0;
	wr_mas->vacant_height = 0;
	wr_mas->span_nodes = 0;
}

/*
 * mas_wr_reset() - Reset @wr_mas->mas to ma_start and sanitize @wr_mas.
 * @wr_mas: The maple write state
 */
static inline void mas_wr_reset(struct ma_wr_state *wr_mas)
{
	mas_reset(wr_mas->mas);
	mas_wr_start(wr_mas);
}

static inline
void wr_mas_setup(struct ma_wr_state *wr_mas, struct ma_state *mas)
{
	wr_mas->node = mas_mn(mas);
	wr_mas->type = mas_node_type(mas, mas->node);
	if (node_is_32b(wr_mas->type))
		wr_mas->pivots32 = ma_pivots32(wr_mas->node, wr_mas->type);
	else
		wr_mas->pivots = ma_pivots(wr_mas->node, wr_mas->type);
	wr_mas->slots = ma_slots(wr_mas->node, wr_mas->type);
	wr_mas->r_min = mas_safe_min(mas, wr_mas->node, wr_mas->type,
				     mas->offset);
	wr_mas->r_max = mas_safe_pivot(mas, wr_mas->node, wr_mas->type,
				       mas->offset);
}

static inline
void wr_mas_ascend(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;

	mas_ascend(mas);
	wr_mas_setup(wr_mas, mas);
	mas->end = ma_data_end(wr_mas->node, wr_mas->type, mas->min, mas->max);
	/* Careful, this may be wrong.. */
	wr_mas->end_piv = wr_mas->r_max;
	wr_mas->offset_end = mas->offset;
}

/* Read a pivot from the write state's cached node, width-aware. */
static inline u64 wr_piv(const struct ma_wr_state *wr_mas, unsigned char offset)
{
	if (node_is_32b(wr_mas->type))
		return wr_mas->mas->min + wr_mas->pivots32[offset];
	return wr_mas->mas->min + wr_mas->pivots[offset];
}

/* Write a pivot into the write state's cached node, width-aware. */
static inline
void wr_set_piv(struct ma_wr_state *wr_mas, unsigned char offset, u64 val)
{
	u64 delta = val - wr_mas->mas->min;

	ma_warn_pivot(wr_mas->type, wr_mas->mas->min, val);
	if (node_is_32b(wr_mas->type))
		WRITE_ONCE(wr_mas->pivots32[offset], (u32)delta);
	else
		WRITE_ONCE(wr_mas->pivots[offset], delta);
}

/*
 * ma_leaf_max_gap64() / ma_leaf_max_gap32() - Largest gap in a non-dense leaf.
 *
 * The pivots are deltas from the node minimum, so a gap is the difference of
 * two of them, or of the first and 0, or of the span and the last.  The first
 * implied pivot optimizes the loop; slot 1 may be skipped on a gap in slot 0.
 */
static inline u64 ma_leaf_max_gap64(struct maple_node *mn, enum maple_type mt,
		u64 min, u64 max, u64 *pivots, void __rcu **slots)
{
	u64 span = max - min;
	u64 pstart, gap, max_gap = 0;
	unsigned char i, max_piv;

	if (likely(!slots[0])) {
		max_gap = pivots[0] + 1;
		i = 2;
	} else {
		i = 1;
	}

	max_piv = ma_data_end64(mn, mt, pivots, span) - 1;
	if (!slots[max_piv + 1]) {
		gap = span - pivots[max_piv];
		if (gap > max_gap)
			max_gap = gap;

		if (max_gap > pivots[max_piv])
			return max_gap;
	}

	for (; i <= max_piv; i++) {
		if (likely(slots[i]))
			continue;

		pstart = pivots[i - 1];
		gap = pivots[i] - pstart;
		if (gap > max_gap)
			max_gap = gap;
		i++;	/* There cannot be two gaps in a row. */
	}
	return max_gap;
}

static inline u64 ma_leaf_max_gap32(struct maple_node *mn, enum maple_type mt,
		u64 min, u64 max, u32 *pivots, void __rcu **slots)
{
	u64 span = max - min;
	u64 pstart, gap, max_gap = 0;
	unsigned char i, max_piv;

	ma_warn_narrow(mt, span);
	if (likely(!slots[0])) {
		max_gap = pivots[0] + 1;
		i = 2;
	} else {
		i = 1;
	}

	max_piv = ma_data_end32(mn, mt, pivots, span) - 1;
	if (!slots[max_piv + 1]) {
		gap = span - pivots[max_piv];
		if (gap > max_gap)
			max_gap = gap;

		if (max_gap > pivots[max_piv])
			return max_gap;
	}

	for (; i <= max_piv; i++) {
		if (likely(slots[i]))
			continue;

		pstart = pivots[i - 1];
		gap = pivots[i] - pstart;
		if (gap > max_gap)
			max_gap = gap;
		i++;	/* There cannot be two gaps in a row. */
	}
	return max_gap;
}

static noinline
u64 ma_leaf_max_gap(struct maple_node *mn, enum maple_type mt, u64 min, u64 max,
		void __rcu **slots)
{
	unsigned char i;
	u64 gap, max_gap;

	if (unlikely(ma_is_dense(mt))) {
		gap = max_gap = 0;
		for (i = 0; i <= max - min; i++) {
			if (slots[i]) {
				if (gap > max_gap)
					max_gap = gap;
				gap = 0;
			} else {
				gap++;
			}
		}
		if (gap > max_gap)
			max_gap = gap;
		return max_gap;
	}

	if (node_is_32b(mt))
		return ma_leaf_max_gap32(mn, mt, min, max, ma_pivots32(mn, mt),
					 slots);

	return ma_leaf_max_gap64(mn, mt, min, max, ma_pivots(mn, mt), slots);
}

/*
 * The arrays of an allocation node the gap climb reads and writes at every
 * level, by its width: a parent is an allocation node of one width or the
 * other, so this is one test, not a switch per array.
 */
struct ma_arange {
	void __rcu **slots;
	union {
		u64 *g64;
		u32 *g32;
	};
	struct maple_metadata *meta;
	bool is32;
};

static __always_inline
void ma_arange_of(struct ma_arange *a, struct maple_node *node,
		enum maple_type type)
{
	if (type == maple_arange_32) {
		a->is32 = true;
		a->slots = node->ma32.slot;
		a->g32 = node->ma32.gap;
		a->meta = &node->ma32.meta;
	} else {
		a->is32 = false;
		a->slots = node->ma64.slot;
		a->g64 = node->ma64.gap;
		a->meta = &node->ma64.meta;
	}
}

static __always_inline
u64 ma_arange_gap(const struct ma_arange *a, unsigned char offset)
{
	if (a->is32)
		return a->g32[offset];
	return a->g64[offset];
}

static __always_inline
void ma_arange_set_gap(const struct ma_arange *a, unsigned char offset, u64 gap)
{
	ma_warn_narrow(a->is32 ? maple_arange_32 : maple_arange_64, gap);
	if (a->is32)
		a->g32[offset] = gap;
	else
		a->g64[offset] = gap;
}

/*
 * ma_arange_max_gap() - Get the maximum gap in an allocation node (non-leaf)
 * @a: The node's arrays
 * @off: Pointer to store the offset location of the gap.
 *
 * Uses the metadata data end to scan backwards across set gaps.
 *
 * Return: The maximum gap value
 */
static inline u64
ma_arange_max_gap(const struct ma_arange *a, unsigned char *off)
{
	unsigned char offset, i;
	u64 max_gap = 0;

	i = offset = a->meta->end;
	if (a->is32) {
		do {
			if (a->g32[i] > max_gap) {
				max_gap = a->g32[i];
				offset = i;
			}
		} while (i--);
	} else {
		do {
			if (a->g64[i] > max_gap) {
				max_gap = a->g64[i];
				offset = i;
			}
		} while (i--);
	}

	*off = offset;
	return max_gap;
}

/*
 * ma_has_null() - Is there a NULL entry in @node, or below it?
 * @mt: The maple tree
 * @node: The maple node
 * @type: The maple node type
 * @min: The first index of the node
 * @max: The last index of the node
 *
 * A leaf is scanned; an internal node asks its children's NULL bits.
 */
static bool ma_has_null(struct maple_tree *mt, struct maple_node *node,
			enum maple_type type, u64 min, u64 max)
{
	void __rcu **slots = ma_slots(node, type);
	unsigned char i, end;

	if (ma_is_dense(type))
		end = max - min;
	else
		end = ma_data_end(node, type, min, max);

	if (ma_is_leaf(type)) {
		for (i = 0; i <= end; i++) {
			if (!mt_slot_locked(mt, slots, i))
				return true;
		}
	} else {
		for (i = 0; i <= end; i++) {
			if (mte_has_null(mt_slot_locked(mt, slots, i)))
				return true;
		}
	}

	return false;
}

/* ma_child_null() - True if any child slot of @node has the NULL bit set. */
static bool ma_child_null(struct maple_tree *mt, struct maple_node *node,
			  enum maple_type type)
{
	void __rcu **slots = ma_slots(node, type);
	unsigned char i;

	for (i = 0; i < mt_slots[type]; i++) {
		if (mte_has_null(mt_slot_locked(mt, slots, i)))
			return true;
	}

	return false;
}

/* mas_slot_null() - Set child slot NULL bit to @has; return old bit. */
static __always_inline
bool mas_slot_null(struct ma_state *mas, void __rcu **slots,
		unsigned char offset, bool has)
{
	struct maple_enode *cur = mas_slot_locked(mas, slots, offset);
	bool was = mte_has_null(cur);

	if (was == has)
		return was;

	if (has)
		rcu_assign_pointer(slots[offset], mte_set_null(cur));
	else
		rcu_assign_pointer(slots[offset], mte_clear_null(cur));

	return was;
}

/* Write @has as the NULL bit of the root. */
static void mas_root_null(struct ma_state *mas, bool has)
{
	struct maple_enode *cur = mas_root_locked(mas);

	if (mte_has_null(cur) == has)
		return;

	if (has)
		rcu_assign_pointer(mas->tree->ma_root, mte_set_null(cur));
	else
		rcu_assign_pointer(mas->tree->ma_root, mte_clear_null(cur));
}

/*
 * mas_parent_gap() - Set the parent gap and any gaps above, as needed
 * @mas: The maple state
 * @offset: The gap offset in the parent to set
 * @new: The new gap value.
 *
 * Set the parent gap then continue to set the gap upwards, using the metadata
 * of the parent to see if it is necessary to check the node above.
 */
static noinline void mas_parent_gap(struct ma_state *mas,
		const struct ma_parent *parent, u64 new)
{
	u64 meta_gap = 0;
	struct maple_node *pnode = parent->node;
	enum maple_type pmt = parent->type;
	unsigned char offset = parent->slot;
	struct maple_enode *penode = mt_mk_node(pnode, pmt);
	unsigned char meta_offset;
	struct ma_parent p;
	struct ma_arange a;

ascend:
	MAS_BUG_ON(mas, pmt != maple_arange_64 && pmt != maple_arange_32);
	ma_arange_of(&a, pnode, pmt);
	meta_offset = a.meta->gap;
	meta_gap = ma_arange_gap(&a, meta_offset);

	ma_arange_set_gap(&a, offset, new);
	mas_slot_null(mas, a.slots, offset, new > 0);

	if (meta_gap == new)
		goto done;

	if (offset != meta_offset) {
		if (meta_gap > new)
			goto done;

		a.meta->gap = offset;
	} else if (new < meta_gap) {
		new = ma_arange_max_gap(&a, &meta_offset);
		a.meta->gap = meta_offset;
	}

	/* Go to the parent node. */
	if (!mas_load_parent(mas, penode, &p))
		goto done;

	pnode = p.node;
	pmt = p.type;
	offset = p.slot;
	penode = mt_mk_node(pnode, pmt);
	goto ascend;

done:
	if (ma_is_root(pnode))
		mas_root_null(mas, ma_arange_gap(&a, a.meta->gap) > 0);
}

static noinline void mas_set_parent_gap(struct ma_state *mas,
		const struct ma_parent *p, u64 p_gap, u64 new)
{
	unsigned char meta_offset = ma_meta_gap(p->node, p->type);

	if (likely(p->slot != meta_offset && p_gap && new &&
		   ma_gap(p->node, p->type, meta_offset) >= new)) {
		if (p->type == maple_arange_32)
			p->node->ma32.gap[p->slot] = new;
		else
			p->node->ma64.gap[p->slot] = new;
		return;
	}
	mas_parent_gap(mas, p, new);
}

static __always_inline void mas_update_gap_known(struct ma_state *mas,
		u64 gap)
{
	struct ma_parent p;
	u64 p_gap;

	if (unlikely(!mas_load_parent(mas, mas->node, &p)))
		return;

	p_gap = ma_gap(p.node, p.type, p.slot);
	if (p_gap != gap)
		mas_set_parent_gap(mas, &p, p_gap, gap);
}

/*
 * mas_wr_update_leaf_gap() - Recompute a leaf's max gap after a non-NULL store
 * that may have shrunk the largest gap, and update its parent if changed.
 */
static noinline void mas_wr_update_leaf_gap(struct ma_wr_state *wr_mas,
		const struct ma_parent *p, u64 p_gap)
{
	struct ma_state *mas = wr_mas->mas;
	struct maple_node *mn = mas_mn(mas);
	u64 max_gap;

	max_gap = ma_leaf_max_gap(mn, wr_mas->type, mas->min, mas->max,
				  ma_slots(mn, wr_mas->type));
	if (p_gap != max_gap)
		mas_set_parent_gap(mas, p, p_gap, max_gap);
}

/* ma_marks_lost() - Subset of @lost absent from every slot of @node. */
static inline u8 ma_marks_lost(struct maple_node *node, enum maple_type type,
		u8 lost)
{
	u8 *marks = ma_marks(node, type);

	for (unsigned int i = 0; lost && i < mt_slots[type]; i++)
		lost &= ~READ_ONCE(marks[i]);

	return lost;
}

/* mas_set_parent_marks() - Sync parent mark byte for @mas->node. */
static inline u8 mas_set_parent_marks(struct ma_state *mas, u8 marks)
{
	struct ma_parent p;
	u8 *pmarks;
	u8 lost;

	if (unlikely(!mas_load_parent(mas, mas->node, &p)))
		return 0;

	pmarks = ma_marks(p.node, p.type);
	lost = READ_ONCE(pmarks[p.slot]);
	if (unlikely(marks & ~lost))
		WRITE_ONCE(pmarks[p.slot], lost | marks);
	return lost & ~marks;
}

/* mte_update_mark() - Clear @mark up ancestors until a sibling holds it. */
static void mte_update_mark(struct ma_state *mas, struct maple_enode *enode,
		enum maple_type type, mt_mark_t mark)
{
	struct ma_parent p;
	u8 *pmarks;

	while (mas_load_parent(mas, enode, &p) &&
	       ma_marks_lost(mte_to_node(enode), type, BIT(mark))) {
		u8 old;

		type = p.type;
		pmarks = ma_marks(p.node, type);
		old = READ_ONCE(pmarks[p.slot]);
		if (!(old & BIT(mark)))
			break;
		WRITE_ONCE(pmarks[p.slot], old & ~BIT(mark));
		enode = mt_mk_node(p.node, type);
	}
}

/*
 * mte_update_parents() - Propagate lost marks and NULL-bit updates up from
 * @enode to the first ancestor that stops the change or to the root.
 */
static void mte_update_parents(struct ma_state *mas, struct maple_enode *enode,
			       u8 lost, bool has)
{
	struct ma_parent p;
	void __rcu **slots;
	bool null_done = false;

	while (mas_load_parent(mas, enode, &p)) {
		if (lost)
			lost = ma_marks_lost(mte_to_node(enode),
					     mas_node_type(mas, enode), lost);

		if (!lost && null_done)
			return;

		if (lost) {
			u8 *pmarks = ma_marks(p.node, p.type);
			u8 old = READ_ONCE(pmarks[p.slot]);

			lost &= old;
			if (lost)
				WRITE_ONCE(pmarks[p.slot], old & ~lost);
		}

		enode = mt_mk_node(p.node, p.type);
		if (null_done)
			continue;

		slots = ma_slots(p.node, p.type);
		if (mas_slot_null(mas, slots, p.slot, has) == has)
			null_done = true;
		else if (!has && ma_child_null(mas->tree, p.node, p.type))
			null_done = true;
	}

	if (!null_done)
		mas_root_null(mas, has);
}

/*
 * __mas_wr_update_parents() - Update parent NULL bits and cleared marks after
 * a leaf write.
 */
static noinline void __mas_wr_update_parents(struct ma_wr_state *wr_mas,
					     u8 lost)
{
	struct ma_state *mas = wr_mas->mas;
	bool has;

	has = !wr_mas->entry ||
	      ma_has_null(mas->tree, mas_mn(mas), wr_mas->type, mas->min,
			  mas->max);
	if (mt_is_alloc(mas->tree)) {
		mas_root_null(mas, has);
		return;
	}

	mte_update_parents(mas, mas->node, lost, has);
}

/*
 * mas_wr_update_parents_nonalloc() - Update NULL/marks on non-alloc parents.
 */
static noinline void mas_wr_update_parents_nonalloc(struct ma_wr_state *wr_mas,
						    const struct ma_parent *p,
						    u8 lost)
{
	struct ma_state *mas = wr_mas->mas;

	if (!lost &&
	    mte_has_null(mas_slot_locked(mas, ma_slots(p->node, p->type),
					 p->slot))) {
		if (!wr_mas->entry)
			return;
		if (likely(!ma_is_dense(wr_mas->type)) && !wr_mas->content &&
		    (wr_mas->r_min < mas->index || wr_mas->r_max > mas->last))
			return;
	}

	__mas_wr_update_parents(wr_mas, lost);
}

static __always_inline void mas_wr_update_parents(struct ma_wr_state *wr_mas,
						  u8 lost)
{
	struct ma_state *mas = wr_mas->mas;
	struct ma_parent p;

	if (likely(mas_load_parent(mas, mas->node, &p))) {
		if (likely(mas->tree_type == MAPLE_TYPE_ALLOC)) {
			u64 p_gap = ma_gap(p.node, p.type, p.slot);

			if (!wr_mas->entry) {
				u64 max_gap = mas->last - mas->index + 1;

				if (max_gap > p_gap)
					mas_set_parent_gap(mas, &p, p_gap,
							   max_gap);
				return;
			}
			if (likely(!ma_is_dense(wr_mas->type)) &&
			    wr_mas->end_piv - wr_mas->r_min + 1 < p_gap)
				return;
			mas_wr_update_leaf_gap(wr_mas, &p, p_gap);
			return;
		}
		mas_wr_update_parents_nonalloc(wr_mas, &p, lost);
		return;
	}

	if (mte_has_null(mas_root_locked(mas))) {
		if (!wr_mas->entry)
			return;
		if (likely(!ma_is_dense(wr_mas->type)) && !wr_mas->content &&
		    (wr_mas->r_min < mas->index || wr_mas->r_max > mas->last))
			return;
	}

	__mas_wr_update_parents(wr_mas, lost);
}

static noinline void mas_wr_update_parents_out(struct ma_wr_state *wr_mas,
					       u8 lost)
{
	mas_wr_update_parents(wr_mas, lost);
}
/* mas_wr_clear_marks() - Clear marks on @mas->offset; return bits cleared. */
static inline u8 mas_wr_clear_marks(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	u8 *marks;
	u8 lost;

	if (!mt_has_marks(mas->tree))
		return 0;

	/* Order NULL slot store before clearing marks for RCU readers. */
	if (mt_in_rcu(mas->tree))
		smp_wmb();

	marks = ma_marks(wr_mas->node, wr_mas->type);
	lost = READ_ONCE(marks[mas->offset]);
	WRITE_ONCE(marks[mas->offset], 0);
	return lost;
}

/*
 * mas_adopt_children() - Set the parent pointer of all nodes in @parent to
 * @parent with the slot encoded.
 * @mas: the maple state (for the tree)
 * @parent: the maple encoded node containing the children.
 */
static inline void mas_adopt_children(struct ma_state *mas,
		struct maple_enode *parent)
{
	enum maple_type type = mas_node_type(mas, parent);
	struct maple_node *node = mte_to_node(parent);
	void __rcu **slots = ma_slots(node, type);
	unsigned char end;

	end = ma_data_end(node, type, mas->min, mas->max);
	mas_set_parent_slots(mas, parent, slots, 0, end + 1);
}

static noinline void mas_put_root_in_tree(struct ma_state *mas,
					  struct maple_enode *old_enode,
					  char new_height)
	__must_hold(mas->tree->ma_lock)
{
	struct maple_enode *held = mas_root_locked(mas);

	if (mte_has_null(held))
		mas->node = mte_set_null(mas->node);
	else
		mas->node = mte_clear_null(mas->node);
	ma_set_parent(mas_mn(mas), mas_tree_parent(mas));
	mas->root_64b = !node_is_32b(mte_base_type(mas->node));
	rcu_assign_pointer(mas->tree->ma_root, mte_mk_root(mas->node));
	mt_set_height(mas->tree, new_height);
	mte_set_node_dead(old_enode);
}

/*
 * mas_put_in_tree() - Put a new node in the tree, smp_wmb(), and mark the old
 * node as dead.
 * @mas: the maple state with the new node
 * @old_enode: The old maple encoded node to replace.
 * @new_height: if we are inserting a root node, update the height of the tree
 */
static inline void mas_put_in_tree(struct ma_state *mas,
		struct maple_enode *old_enode, char new_height)
	__must_hold(mas->tree->ma_lock)
{
	struct ma_parent p;
	struct maple_enode *held;
	void __rcu **slots;

	/* The NULL bit the tree held stays, so the walk up sees the change. */
	if (unlikely(!mas_load_parent(mas, mas->node, &p))) {
		mas_put_root_in_tree(mas, old_enode, new_height);
		return;
	}

	slots = ma_slots(p.node, p.type);
	held = mas_slot_locked(mas, slots, p.slot);
	if (mte_has_null(held))
		mas->node = mte_set_null(mas->node);
	else
		mas->node = mte_clear_null(mas->node);
	rcu_assign_pointer(slots[p.slot], mas->node);
	mte_set_node_dead(old_enode);
}

/*
 * mas_replace_node() - Replace a node by putting it in the tree, marking it
 * dead, and freeing it.
 * the parent encoding to locate the maple node in the tree.
 * @mas: the ma_state with @mas->node pointing to the new node.
 * @old_enode: The old maple encoded node.
 * @new_height: The new height of the tree as a result of the operation
 */
static inline void mas_replace_node(struct ma_state *mas,
		struct maple_enode *old_enode, unsigned char new_height)
	__must_hold(mas->tree->ma_lock)
{
	mas_put_in_tree(mas, old_enode, new_height);
	mas_free(mas, old_enode);
}

/*
 * mas_find_child() - Find a child who has the parent @mas->node.
 * @mas: the maple state with the parent.
 * @child: the maple state to store the child.
 */
static inline bool mas_find_child(struct ma_state *mas, struct ma_state *child)
	__must_hold(mas->tree->ma_lock)
{
	enum maple_type mt;
	unsigned char offset;
	unsigned char end;
	struct maple_enode *entry;
	struct maple_node *node;
	void __rcu **slots;

	mt = mas_node_type(mas, mas->node);
	node = mas_mn(mas);
	slots = ma_slots(node, mt);
	end = ma_data_end(node, mt, mas->min, mas->max);
	for (offset = mas->offset; offset <= end; offset++) {
		entry = mas_slot_locked(mas, slots, offset);
		if (mte_parent(entry) == node) {
			*child = *mas;
			mas->offset = offset + 1;
			child->offset = offset;
			mas_descend(child);
			child->offset = 0;
			return true;
		}
	}
	return false;
}

/*
 * mas_leaf_set_meta() - Set the metadata of a leaf if possible.
 * @node: The maple node
 * @mt: The maple type
 * @end: The node end
 */
static inline void mas_leaf_set_meta(struct maple_node *node,
		enum maple_type mt, unsigned char end)
{
	if (end < mt_slots[mt] - 1)
		ma_set_meta(node, mt, 0, end);
}

/*
 * mas_prev_sibling() - Find the previous node with the same parent.
 * @mas: the maple state
 *
 * Return: True if there is a previous sibling, false otherwise.
 */
static inline bool mas_prev_sibling(struct ma_state *mas)
{
	unsigned int p_slot = mte_parent_slot(mas->node);

	/* For root node, p_slot is set to 0 by mte_parent_slot(). */
	if (!p_slot)
		return false;

	mas_ascend(mas);
	mas->offset = p_slot - 1;
	mas_descend(mas);
	return true;
}

/*
 * mas_next_sibling() - Find the next node with the same parent.
 * @mas: the maple state
 *
 * Return: true if there is a next sibling, false otherwise.
 */
static inline bool mas_next_sibling(struct ma_state *mas)
{
	MA_STATE(parent, mas->tree, mas->index, mas->last);

	if (mte_is_root(mas->node))
		return false;

	parent = *mas;
	mas_ascend(&parent);
	parent.offset = mte_parent_slot(mas->node) + 1;
	if (parent.offset > mas_data_end(&parent))
		return false;

	*mas = parent;
	mas_descend(mas);
	return true;
}

/* Range leaf type that a dense leaf collapses to (always fits 32-bit). */
static inline enum maple_type mt_leaf_type(struct maple_tree *mt)
{
	if (mt_has_marks(mt))
		return maple_mleaf_32;

	return maple_leaf_32;
}

static inline enum maple_type mt_dense_type(struct maple_tree *mt)
{
	return mt_has_marks(mt) ? maple_mdense : maple_dense;
}

/*
 * ma_dense_count() - Number of range entries (values + NULL runs) in slots
 * @start..@end of a dense leaf.
 */
static unsigned char ma_dense_count(struct maple_tree *mt, void __rcu **slots,
		unsigned char start, unsigned char end)
{
	unsigned char count = 0;
	bool run = false;

	for (; start <= end; start++) {
		if (mt_slot_locked(mt, slots, start)) {
			count++;
			run = false;
		} else if (!run) {
			count++;
			run = true;
		}
	}

	return count;
}

/*
 * ma_scan32() - Find the first pivot at or above delta @r.
 *
 * Unused pivots hold all ones so non-full nodes stop without reading data_end.
 * Unrolling gives one predicted exit branch per level instead of serializing
 * the next node load behind a branchless count.
 */
static __always_inline
unsigned int ma_scan32(const u32 *pivots, unsigned int count, u32 r)
{
	unsigned int offset;

	unrolled_count(MAPLE_NODE_SLOTS)
	for (offset = 0; offset < count; offset++) {
		if (READ_ONCE(pivots[offset]) >= r)
			break;
	}

	return offset;
}

static __always_inline
unsigned int ma_scan64(const u64 *pivots, unsigned int count, u64 r)
{
	unsigned int offset;

	unrolled_count(MAPLE_NODE_SLOTS)
	for (offset = 0; offset < count; offset++) {
		if (READ_ONCE(pivots[offset]) >= r)
			break;
	}

	return offset;
}

static __always_inline unsigned int ma_scan_node(struct maple_node *node,
		enum maple_type type, unsigned int count, u64 rel)
{
	if (node_is_32b(type))
		return ma_scan32(ma_pivots32(node, type), count, rel);

	return ma_scan64(ma_pivots(node, type), count, rel);
}

/*
 * mas_wr_dense_walk() - Locate @mas->index (and its NULL run, if NULL) in a
 * dense leaf.
 */
static noinline void mas_wr_dense_walk(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	void __rcu **slots;
	unsigned char offset, end;

	wr_mas->node = mas_mn(mas);
	slots = ma_slots(wr_mas->node, wr_mas->type);
	end = mas->end = mas->max - mas->min;
	offset = mas->index - mas->min < end ? mas->index - mas->min : end;
	wr_mas->offset_end = offset;
	if (!mas_slot_locked(mas, slots, offset)) {
		while (offset && !mas_slot_locked(mas, slots, offset - 1))
			offset--;

		while (wr_mas->offset_end < end &&
		       !mas_slot_locked(mas, slots, wr_mas->offset_end + 1))
			wr_mas->offset_end++;
	}

	wr_mas->r_min = mas->min + offset;
	wr_mas->r_max = mas->min + wr_mas->offset_end;
	mas->offset = offset;
}

/*
 * ma_wr_node_walk() - Locate @mas->index under write lock.
 * Hot callers pass constant @type so pivot width and bounds fold.
 */
static __always_inline
void ma_wr_node_walk(struct ma_wr_state *wr_mas, enum maple_type type)
{
	struct ma_state *mas = wr_mas->mas;
	struct maple_node *node = mas_mn(mas);
	unsigned char count, offset;
	u64 rel;

	BUILD_BUG_ON(offsetof(struct maple_mrange_32, pivot) !=
		     offsetof(struct maple_range_32, pivot));
	BUILD_BUG_ON(offsetof(struct maple_arange_32, pivot) !=
		     offsetof(struct maple_range_32, pivot));
	BUILD_BUG_ON(offsetof(struct maple_mrange_64, pivot) !=
		     offsetof(struct maple_range_64, pivot));
	BUILD_BUG_ON(offsetof(struct maple_arange_64, pivot) !=
		     offsetof(struct maple_range_64, pivot));

	wr_mas->node = node;
	offset = mas->offset;

	/*
	 * The pivots are deltas from the node minimum, so compare the index as
	 * one.  A promoting store lies above a 32-bit node's range, so the
	 * compare stays u64 here.
	 */
	rel = mas->index - mas->min;
	if (node_is_32b(type)) {
		u32 *pivots = node->mr32.pivot;

		count = ma_data_end32(node, type, pivots, mas->max - mas->min);
		mas->end = count;
		wr_mas->pivots32 = pivots;
		while (offset < count && rel > pivots[offset])
			offset++;
		wr_mas->r_max = offset < count ?
				mas->min + pivots[offset] : mas->max;
		wr_mas->r_min = offset ?
				mas->min + pivots[offset - 1] + 1 : mas->min;
	} else {
		u64 *pivots = node->mr64.pivot;

		count = ma_data_end64(node, type, pivots, mas->max - mas->min);
		mas->end = count;
		wr_mas->pivots = pivots;
		while (offset < count && rel > pivots[offset])
			offset++;
		wr_mas->r_max = offset < count ?
				mas->min + pivots[offset] : mas->max;
		wr_mas->r_min = offset ?
				mas->min + pivots[offset - 1] + 1 : mas->min;
	}
	wr_mas->offset_end = mas->offset = offset;
}

/*
 * mas_wr_node_walk() - Find the correct offset for the index in the @mas.
 *                      If @mas->index cannot be found within the containing
 *                      node, we traverse to the last entry in the node.
 * @wr_mas: The maple write state
 */
static inline void mas_wr_node_walk(struct ma_wr_state *wr_mas)
{
	if (unlikely(ma_is_dense(wr_mas->type))) {
		mas_wr_dense_walk(wr_mas);
		return;
	}

	ma_wr_node_walk(wr_mas, wr_mas->type);
}

static noinline void rebalance_sib(struct ma_state *parent, struct ma_state *sib)
{
	*sib = *parent;
	/* Prioritize move right to pull data left */
	if (sib->offset < sib->end)
		sib->offset++;
	else
		sib->offset--;

	mas_descend(sib);
	sib->end = mas_data_end(sib);
}

static inline
void spanning_sib(struct ma_wr_state *l_wr_mas,
		struct ma_wr_state *r_wr_mas, struct ma_state *nneighbour)
{
	struct ma_state l_tmp = *l_wr_mas->mas;
	struct ma_state r_tmp = *r_wr_mas->mas;
	unsigned char depth = 0;

	do {
		mas_ascend(&r_tmp);
		mas_ascend(&l_tmp);
		depth++;
		if (r_tmp.offset < mas_data_end(&r_tmp)) {
			r_tmp.offset++;
			mas_descend(&r_tmp);
			r_tmp.offset = 0;
			while (--depth)
				mas_descend(&r_tmp);

			r_tmp.end = mas_data_end(&r_tmp);
			*nneighbour = r_tmp;
			return;
		} else if (l_tmp.offset) {
			l_tmp.offset--;
			do {
				mas_descend(&l_tmp);
				l_tmp.offset = mas_data_end(&l_tmp);
			} while (--depth);

			l_tmp.end = l_tmp.offset;
			*nneighbour = l_tmp;
			return;
		}
	} while (!mte_is_root(r_tmp.node));

	WARN_ON_ONCE(1);
}

/*
 * mas_topiary_node() - Dispose of a single node
 * @mas: The maple state for pushing nodes
 * @in_rcu: If the tree is in rcu mode
 *
 * The node will either be RCU freed or pushed back on the maple state.
 */
static inline void mas_topiary_node(struct ma_state *mas,
		struct ma_state *tmp_mas, bool in_rcu)
{
	struct maple_node *tmp;
	struct maple_enode *enode;

	if (mas_is_none(tmp_mas))
		return;

	enode = tmp_mas->node;
	tmp = mte_to_node(enode);
	mte_set_node_dead(enode);
	ma_free_rcu(tmp);
}

/*
 * mas_topiary_replace() - Replace the data with new data, then repair the
 * parent links within the new tree.  Iterate over the dead sub-tree and collect
 * the dead subtrees and topiary the nodes that are no longer of use.
 *
 * The new tree will have up to three children with the correct parent.  Keep
 * track of the new entries as they need to be followed to find the next level
 * of new entries.
 *
 * The old tree will have up to three children with the old parent.  Keep track
 * of the old entries as they may have more nodes below replaced.  Nodes within
 * [index, last] are dead subtrees, others need to be freed and followed.
 *
 * @mas: The maple state pointing at the new data
 * @old_enode: The maple encoded node being replaced
 * @new_height: The new height of the tree as a result of the operation
 *
 */
static inline void mas_topiary_replace(struct ma_state *mas,
		struct maple_enode *old_enode, unsigned char new_height)
{
	struct ma_state tmp[3], tmp_next[3];
	MA_TOPIARY(subtrees, mas->tree);
	bool in_rcu;
	int i, n;

	/* Place data in tree & then mark node as old */
	mas_put_in_tree(mas, old_enode, new_height);

	/* Update the parent pointers in the tree */
	tmp[0] = *mas;
	tmp[0].offset = 0;
	tmp[1].status = ma_none;
	tmp[2].status = ma_none;
	while (!mte_is_leaf(tmp[0].node)) {
		n = 0;
		for (i = 0; i < 3; i++) {
			if (mas_is_none(&tmp[i]))
				continue;

			while (n < 3) {
				if (!mas_find_child(&tmp[i], &tmp_next[n]))
					break;
				n++;
			}

			mas_adopt_children(&tmp[i], tmp[i].node);
		}

		if (MAS_WARN_ON(mas, n == 0))
			break;

		while (n < 3)
			tmp_next[n++].status = ma_none;

		for (i = 0; i < 3; i++)
			tmp[i] = tmp_next[i];
	}

	/* Collect the old nodes that need to be discarded */
	if (mte_is_leaf(old_enode))
		return mas_free(mas, old_enode);

	tmp[0] = *mas;
	tmp[0].offset = 0;
	tmp[0].node = old_enode;
	tmp[1].status = ma_none;
	tmp[2].status = ma_none;
	in_rcu = mt_in_rcu(mas->tree);
	do {
		n = 0;
		for (i = 0; i < 3; i++) {
			if (mas_is_none(&tmp[i]))
				continue;

			while (n < 3) {
				if (!mas_find_child(&tmp[i], &tmp_next[n]))
					break;

				if ((tmp_next[n].min >= tmp_next->index) &&
				    (tmp_next[n].max <= tmp_next->last)) {
					mat_add(&subtrees, tmp_next[n].node);
					tmp_next[n].status = ma_none;
				} else {
					n++;
				}
			}
		}

		if (MAS_WARN_ON(mas, n == 0))
			break;

		while (n < 3)
			tmp_next[n++].status = ma_none;

		for (i = 0; i < 3; i++) {
			mas_topiary_node(mas, &tmp[i], in_rcu);
			tmp[i] = tmp_next[i];
		}
	} while (!mte_is_leaf(tmp[0].node));

	for (i = 0; i < 3; i++)
		mas_topiary_node(mas, &tmp[i], in_rcu);

	mas_mat_destroy(mas, &subtrees);
}

/*
 * node_copy() - Copy from one node to another.
 *
 * @mas: The maple state
 * @s: The source node's arrays and range
 * @start: The offset into the source to start copying
 * @size: The size to copy (non-zero)
 * @d: The destination's arrays and range
 * @d_start: The start location in the destination node
 *
 * The slots copy as they are, the pivots and the gaps too between nodes of one
 * width and, for the pivots, one minimum; otherwise each is moved to the
 * destination's.
 */
static inline
u64 node_copy(struct ma_state *mas, const struct ma_layout *s,
	unsigned char start, unsigned char size, const struct ma_layout *d,
	unsigned char d_start)
{
	void __rcu **d_slots = ma_layout_slots(d) + d_start;
	unsigned char i;
	u64 d_max;

	WARN_ON_ONCE(d->t.type == maple_copy && s->t.type == maple_copy);
	memcpy(d_slots, ma_layout_slots(s) + start, size * sizeof(void __rcu *));
	if (!ma_is_leaf(d->t.type) && s->t.type == maple_copy)
		mas_set_parent_slots(mas, mt_mk_node(d->node, d->t.type),
				     d_slots, d_start, size);

	if (d->t.gap) {
		/* A parent's, or the copy node's: the source has gaps too. */
		if (s->t.is32 != d->t.is32) {
			for (i = 0; i < size; i++)
				ma_layout_set_gap(d, d_start + i,
						  ma_layout_gap(s, start + i));
		} else if (d->t.is32) {
			memcpy(ma_layout_g32(d) + d_start,
			       ma_layout_g32(s) + start, size * sizeof(u32));
		} else {
			memcpy(ma_layout_g64(d) + d_start,
			       ma_layout_g64(s) + start, size * sizeof(u64));
		}
	} else if (d->t.mark) {
		memcpy(ma_layout_marks(d) + d_start, ma_layout_marks(s) + start,
		       size * sizeof(u8));
	}

	if (start + size - 1 < s->t.pivots)
		d_max = ma_layout_pivot(s, start + size - 1);
	else
		d_max = s->max;

	if (d_start + size <= d->t.pivots)
		ma_layout_set_pivot(d, d_start + size - 1, d_max);

	size--;
	if (!size)
		return d_max;

	if (s->t.is32 == d->t.is32 && s->min == d->min) {
		if (d->t.is32)
			memcpy(ma_layout_p32(d) + d_start,
			       ma_layout_p32(s) + start, size * sizeof(u32));
		else
			memcpy(ma_layout_p64(d) + d_start,
			       ma_layout_p64(s) + start, size * sizeof(u64));
	} else if (!s->t.is32 && !d->t.is32) {
		/* The right half of a split: the deltas move by the minimums. */
		u64 *sp = ma_layout_p64(s) + start;
		u64 *dp = ma_layout_p64(d) + d_start;
		u64 shift = s->min - d->min;

		for (i = 0; i < size; i++) {
			ma_warn_pivot(d->t.type, d->min, s->min + sp[i]);
			dp[i] = sp[i] + shift;
		}
	} else if (s->t.is32 && d->t.is32) {
		u32 *sp = ma_layout_p32(s) + start;
		u32 *dp = ma_layout_p32(d) + d_start;
		u32 shift = (u32)(s->min - d->min);

		for (i = 0; i < size; i++) {
			ma_warn_pivot(d->t.type, d->min, s->min + sp[i]);
			dp[i] = sp[i] + shift;
		}
	} else {
		for (i = 0; i < size; i++)
			ma_layout_set_pivot(d, d_start + i,
					    ma_layout_pivot(s, start + i));
	}

	return d_max;
}

/*
 * ma_clear_range() - Clear slots/gaps/marks in @from..@to and set unused
 * pivots to all ones.
 */
static inline void ma_clear_range(const struct ma_layout *l, unsigned char from,
		unsigned char to)
{
	void __rcu **slots = ma_layout_slots(l);
	unsigned char piv_end = to < l->t.pivots ? to + 1 : l->t.pivots;
	unsigned char i;

	if (l->t.is32) {
		u32 *p = ma_layout_p32(l);

		for (i = from; i < piv_end; i++) {
			slots[i] = NULL;
			p[i] = U32_MAX;
		}
		if (to >= l->t.pivots)
			slots[to] = NULL;
		if (l->t.gap) {
			u32 *g = ma_layout_g32(l);

			for (i = from; i <= to; i++)
				g[i] = 0;
		}
	} else {
		u64 *p = ma_layout_p64(l);

		for (i = from; i < piv_end; i++) {
			slots[i] = NULL;
			p[i] = U64_MAX;
		}
		if (to >= l->t.pivots)
			slots[to] = NULL;
		if (l->t.gap) {
			u64 *g = ma_layout_g64(l);

			for (i = from; i <= to; i++)
				g[i] = 0;
		}
	}
	if (l->t.mark)
		ma_mark_clear_slots(ma_layout_marks(l), from, to - from + 1);
}

static inline void node_clear_range(struct maple_node *node,
		enum maple_type type, unsigned char from, unsigned char to)
{
	struct ma_layout l;

	ma_layout_of(&l, node, type);
	ma_clear_range(&l, from, to);
}

/* Word-atomic tail clear for in-place RCU leaf shifts. */
static noinline void node_clear_range_rcu(struct maple_node *node,
		enum maple_type type, unsigned char from, unsigned char to)
{
	struct ma_layout l;
	void __rcu **slots;
	unsigned char i;

	ma_layout_of(&l, node, type);
	slots = ma_layout_slots(&l);
	if (l.t.is32) {
		u32 *p = ma_layout_p32(&l);

		for (i = from; i <= to; i++) {
			RCU_INIT_POINTER(slots[i], NULL);
			WRITE_ONCE(p[i], U32_MAX);
		}
	} else {
		u64 *p = ma_layout_p64(&l);

		for (i = from; i <= to; i++) {
			RCU_INIT_POINTER(slots[i], NULL);
			WRITE_ONCE(p[i], U64_MAX);
		}
	}
	if (l.t.mark) {
		u8 *m = ma_layout_marks(&l);

		for (i = from; i <= to; i++)
			WRITE_ONCE(m[i], 0);
	}
}

/* ma_finalise() - Clear unused tail from @end and set metadata on @l. */
static noinline void ma_finalise(const struct ma_layout *l, unsigned char end)
{
	unsigned char max_end = mt_slots[l->t.type];
	unsigned char gap_slot;

	if (end < max_end)
		ma_clear_range(l, end, max_end - 1);

	gap_slot = 0;
	if (l->t.gap && !ma_is_leaf(l->t.type)) {
		u64 max_gap = 0;

		for (int i = 0; i < end; i++) {
			u64 gap = ma_layout_gap(l, i);

			if (gap > max_gap) {
				gap_slot = i;
				max_gap = gap;
			}
		}
	}

	if (l->t.type == maple_arange_64 || l->t.type == maple_arange_32)
		ma_layout_set_meta(l, gap_slot, end - 1);
	else if (end <= max_end - 1)
		ma_layout_set_meta(l, gap_slot, end - 1);
}

static inline
void node_finalise(struct maple_node *node, enum maple_type mt,
		   unsigned char end)
{
	struct ma_layout l;

	ma_layout_of(&l, node, mt);
	ma_finalise(&l, end);
}

/* ma_leaf_clear_tail() - Clear unused tail past @new_end and update end. */
static inline void ma_leaf_clear_tail(const struct ma_layout *l,
		unsigned char new_end)
{
	unsigned char last = l->t.pivots;
	void __rcu **slots = ma_layout_slots(l);
	unsigned char i;

	if (new_end >= last) {
		WARN_ON_ONCE(new_end > last);
		return;
	}

	if (l->t.is32) {
		u32 *p = ma_layout_p32(l);

		for (i = new_end + 1; i < last; i++) {
			slots[i] = NULL;
			p[i] = U32_MAX;
		}
	} else {
		u64 *p = ma_layout_p64(l);

		for (i = new_end + 1; i < last; i++) {
			slots[i] = NULL;
			p[i] = U64_MAX;
		}
	}
	slots[last] = NULL;

	if (l->t.mark)
		ma_mark_clear_slots(ma_layout_marks(l), new_end + 1,
				    last - new_end);

	ma_layout_set_meta(l, 0, new_end);
}

struct ma_walk {
	u64 min;
	u64 max;
	void *entry;
	unsigned char offset;
	unsigned char end;
	u16 seq;
};

static noinline unsigned int ma_walk_scan_from(struct maple_node *node,
		enum maple_type type, unsigned int offset, unsigned int limit,
		u64 rel, u64 *piv_prev, u64 *piv_next)
{
	*piv_prev = offset ? ma_piv_once(node, type, offset - 1) : 0;
	*piv_next = 0;
	if (node_is_32b(type)) {
		const u32 *pivots = ma_pivots32(node, type);

		while (offset < limit) {
			u32 p = READ_ONCE(pivots[offset]);

			if (rel <= p) {
				*piv_next = p;
				return offset;
			}
			*piv_prev = p;
			offset++;
		}
		return offset;
	}

	const u64 *pivots = ma_pivots(node, type);

	while (offset < limit) {
		u64 p = READ_ONCE(pivots[offset]);

		if (rel <= p) {
			*piv_next = p;
			return offset;
		}
		*piv_prev = p;
		offset++;
	}
	return offset;
}

#ifdef CONFIG_64BIT
static inline bool ma_walk_leaf_mod_ok(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 index,
		u64 min, u64 max, u16 prev_seq, struct ma_walk *w,
		unsigned int *start_out)
{
	struct maple_metadata *meta = ma_meta(node, type);
	unsigned int count = mt_pivots[type];
	u16 base = prev_seq & ~1U;
	union ma_seq_mod sm1 = ma_seq_read_mod(meta);
	union ma_seq_mod sm2;
	unsigned int offset;
	u64 piv_prev, piv_next;

	*start_out = 0;
	if (!sm1.mod_start || (u16)(sm1.seq - base - 1) > 1)
		return false;

	smp_rmb();
	offset = ma_walk_scan_from(node, type, 0, sm1.mod_start, index - min,
				   &piv_prev, &piv_next);
	if (offset >= sm1.mod_start) {
		*start_out = sm1.mod_start;
		return false;
	}

	w->end = READ_ONCE(meta->end);
	w->entry = mt_slot(mt, ma_slots(node, type), offset);
	smp_rmb();
	sm2 = ma_seq_read_mod(meta);
	if (unlikely(ma_dead_node(node)))
		return false;

	if (sm2.seq != sm1.seq &&
	    !((sm1.seq & 1) && sm2.seq == (u16)(sm1.seq + 1)))
		return false;

	w->min = offset ? min + piv_prev + 1 : min;
	w->max = offset < count ? min + piv_next : max;
	w->offset = offset;
	/*
	 * Return the pre-write even seq so point lookups avoid spinning while
	 * sequential iterators still notice meta.end changes on the next step.
	 */
	w->seq = base;
	return true;
}
#else
static inline bool ma_walk_leaf_mod_ok(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 index,
		u64 min, u64 max, u16 prev_seq, struct ma_walk *w,
		unsigned int *start_out)
{
	*start_out = 0;
	return false;
}
#endif

static noinline
struct ma_walk ma_walk_leaf_spin(struct maple_tree *mt, struct maple_node *node,
		enum maple_type type, u64 index, u64 min, u64 max,
		u16 expect_seq, unsigned int start)
{
	struct maple_metadata *meta = ma_meta(node, type);
	unsigned int count = mt_pivots[type];
	u64 rel = index - min;
	struct ma_walk w;

	ma_seq_collide(node, type);
	for (;;) {
		u16 seq = READ_ONCE(meta->seq);
		unsigned int offset;
		u64 piv_prev = 0, piv_next = 0;

		if (unlikely(seq & 1)) {
			if (unlikely(ma_dead_node(node)))
				break;
			cpu_relax();
			continue;
		}
		smp_rmb();
		offset = ma_walk_scan_from(node, type,
					   seq == expect_seq ? start : 0, count,
					   rel, &piv_prev, &piv_next);
		w.end = READ_ONCE(meta->end);
		w.entry = mt_slot(mt, ma_slots(node, type), offset);
		smp_rmb();
		if (likely(READ_ONCE(meta->seq) == seq)) {
			w.min = offset ? min + piv_prev + 1 : min;
			w.max = offset < count ? min + piv_next : max;
			w.offset = offset;
			w.seq = seq;
			return w;
		}
		if (unlikely(ma_dead_node(node)))
			break;
	}

	return (struct ma_walk) {
		.min = 1,
		.max = 0,
		.seq = MA_SEQ_NONE,
	};
}

static noinline
struct ma_walk ma_walk_leaf_retry(struct maple_tree *mt, struct maple_node *node,
		enum maple_type type, u64 index, u64 min, u64 max, u16 prev_seq)
{
	unsigned int start = 0;
	struct ma_walk w;

	if (ma_walk_leaf_mod_ok(mt, node, type, index, min, max, prev_seq,
				&w, &start))
		return w;

	return ma_walk_leaf_spin(mt, node, type, index, min, max,
				 (prev_seq & ~1U) + 2, start);
}

static noinline
struct ma_walk ma_walk_leaf_full(struct maple_tree *mt, struct maple_node *node,
		enum maple_type type, u64 index, u64 min, u64 max)
{
	unsigned int count = mt_pivots[type];
	unsigned int offset;
	u64 piv_prev, piv_next;
	struct ma_walk w;

	offset = ma_walk_scan_from(node, type, 0, count, index - min,
				   &piv_prev, &piv_next);
	w.end = ma_piv_once(node, type, count - 1) < max - min ?
		count : READ_ONCE(ma_meta(node, type)->end);
	w.entry = mt_slot(mt, ma_slots(node, type), offset);
	w.min = offset ? min + piv_prev + 1 : min;
	w.max = offset < count ? min + piv_next : max;
	w.offset = offset;
	w.seq = MA_SEQ_NONE;
	return w;
}

/*
 * ma_walk_node() - Step through one non-dense node toward @index.
 *
 * Rebalance can leave a 64-bit node under a 32-bit parent, so pivot width
 * comes from @type rather than the parent.  Callers pass @type as a constant.
 */
static __always_inline
struct ma_walk ma_walk_node(struct maple_tree *mt, struct maple_node *node,
		enum maple_type type, u64 index, u64 min, u64 max)
{
	struct ma_walk w;
	unsigned int count = mt_pivots[type];
	unsigned int scan = count - ma_is_leaf(type);
	unsigned int offset;
	u64 piv_prev, piv_next;
	u64 rel = index - min;
	u16 seq = MA_SEQ_NONE;

	if (ma_is_leaf(type)) {
		if (unlikely(!ma_leaf_has_seq(node, type)))
			return ma_walk_leaf_full(mt, node, type, index, min,
						 max);
		seq = READ_ONCE(ma_meta(node, type)->seq);
		if (unlikely(seq & 1))
			return ma_walk_leaf_retry(mt, node, type, index, min,
						  max, seq);
		smp_rmb();
	}

	/* Compare @index as a delta from @min; fits u32 inside 32-bit nodes. */
	if (node_is_32b(type)) {
		const u32 *pivots = ma_pivots32(node, type);

		offset = ma_scan32(pivots, scan, rel);
		piv_prev = READ_ONCE(pivots[offset - (offset != 0)]);
		piv_next = READ_ONCE(pivots[offset - (offset == count)]);
	} else {
		const u64 *pivots = ma_pivots(node, type);

		offset = ma_scan64(pivots, scan, rel);
		piv_prev = READ_ONCE(pivots[offset - (offset != 0)]);
		piv_next = READ_ONCE(pivots[offset - (offset == count)]);
	}

	if (ma_is_leaf(type))
		w.end = READ_ONCE(ma_meta(node, type)->end);

	w.entry = mt_slot(mt, ma_slots(node, type), offset);
	if (ma_is_leaf(type)) {
		smp_rmb();
		if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
			return ma_walk_leaf_retry(mt, node, type, index, min,
						  max, seq);
	}
	w.min = offset ? min + piv_prev + 1 : min;
	w.max = offset < count ? min + piv_next : max;
	w.offset = offset;
	w.seq = seq;
	return w;
}

static __always_inline void *mas_range_walk_leaf(struct ma_state *mas,
		struct maple_enode *enode, struct maple_node *node,
		unsigned char base, u64 index, u64 min, u64 max,
		unsigned char bits)
{
	struct ma_walk w;

	if (unlikely(base == maple_dense)) {
		void __rcu **slots = ma_slots(node, maple_dense | bits);

		w.end = max - min;
		w.seq = MA_SEQ_NONE;
		WARN_ON_ONCE(index - min > w.end);
		w.offset = index - min;
		/* The range comes from this one read of the slot. */
		w.entry = mt_slot(mas->tree, slots, w.offset);
		w.min = w.max = min + w.offset;
		if (!w.entry) {
			unsigned char i;

			for (i = w.offset; i && !mt_slot(mas->tree, slots, i - 1); i--)
				;
			w.min = min + i;
			for (i = w.offset; i < w.end && !mt_slot(mas->tree, slots, i + 1); i++)
				;
			w.max = min + i;
		}
	} else if (base == maple_leaf_32) {
		w = ma_walk_node(mas->tree, node, maple_leaf_32 | bits, index,
				 min, max);
	} else {
		w = ma_walk_node(mas->tree, node, maple_leaf_64 | bits, index,
				 min, max);
	}

	if (unlikely(ma_dead_node(node) || w.min > w.max))
		goto dead_node;

	mas->end = w.end;
	mas->offset = w.offset;
	mas->seq = w.seq;
	mas->index = w.min;
	mas->last = w.max;
	mas->min = min;
	mas->max = max;
	mas->node = enode;
	return w.entry;

dead_node:
	mas_reset(mas);
	return NULL;
}

/*
 * ma_range_walk() - Walk from @mas->node down to the entry at @mas->index.
 * @mas: The maple state
 * @bits: The type bits of the tree
 *
 * The base type of a node decides its width and the tree's bits the rest of
 * its type, so each step sees a constant type when @bits is constant: callers
 * pass it as such.  The loop only descends through parents; a leaf holds no
 * gaps, so only the marks bit completes its type.
 */
static __always_inline void *ma_range_walk(struct ma_state *mas,
		unsigned char bits)
{
	struct maple_node *node;
	struct maple_enode *enode;
	unsigned char base;
	u64 index = mas->index;
	u64 max, min;
	struct ma_walk w;

	enode = mas->node;
	min = mas->min;
	max = mas->max;
	node = mte_to_node(enode);
	base = mte_base_type(enode);
	while (!ma_is_leaf(base)) {
		if (base == maple_range_32)
			w = ma_walk_node(mas->tree, node, maple_range_32 | bits,
					 index, min, max);
		else
			w = ma_walk_node(mas->tree, node, maple_range_64 | bits,
					 index, min, max);
		if (unlikely(ma_dead_node(node))) {
			mas_reset(mas);
			return NULL;
		}

		min = w.min;
		max = w.max;
		enode = w.entry;
		node = mte_to_node(enode);
		base = mte_base_type(enode);
	}

	return mas_range_walk_leaf(mas, enode, node, base, index, min, max,
				   bits & MAPLE_TYPE_MARKS);
}

static noinline void *mas_range_walk_marks(struct ma_state *mas)
{
	return ma_range_walk(mas, MAPLE_TYPE_MARKS);
}

static noinline void *mas_range_walk(struct ma_state *mas)
{
	return ma_range_walk(mas, 0);
}

static inline void *mtree_range_walk(struct ma_state *mas)
{
	struct maple_enode *enode;
	struct maple_node *node;
	unsigned char base;
	u64 index, max, min;
	struct ma_walk w;

	/* A tree holds gaps or marks, never both. */
	if (unlikely(mas->tree_type != MAPLE_TYPE_ALLOC)) {
		if (mas->tree_type == MAPLE_TYPE_MARKS)
			return mas_range_walk_marks(mas);
		return mas_range_walk(mas);
	}

	enode = mas->node;
	index = mas->index;
	min = mas->min;
	max = mas->max;
	node = mte_to_node(enode);
	base = mte_base_type(enode);
	while (!ma_is_leaf(base)) {
		if (base == maple_range_32)
			w = ma_walk_node(mas->tree, node, maple_arange_32,
					 index, min, max);
		else
			w = ma_walk_node(mas->tree, node, maple_arange_64,
					 index, min, max);
		if (unlikely(ma_dead_node(node))) {
			mas_reset(mas);
			return NULL;
		}
		min = w.min;
		max = w.max;
		enode = w.entry;
		node = mte_to_node(enode);
		base = mte_base_type(enode);
	}

	return mas_range_walk_leaf(mas, enode, node, base, index, min, max, 0);
}

/*
 * mas_wmb_replace() - Write memory barrier and replace
 * @mas: The maple state
 * @cp: The maple copy node
 *
 * Updates gap as necessary.
 */
static inline void mas_wmb_replace(struct ma_state *mas, struct maple_copy *cp)
{
	struct maple_enode *old_enode;
	u8 lost = 0;
	bool has;

	old_enode = mas->node;
	mas->node = mt_slot_locked(mas->tree, cp->slot, 0);
	has = mte_has_null(mas->node);

	/* Insert the new data in the tree */
	mas_topiary_replace(mas, old_enode, cp->height);
	if (mt_is_alloc(mas->tree)) {
		if (mte_is_root(mas->node))
			mas_root_null(mas, has);
		else
			mas_update_gap_known(mas, cp->gap[0]);
	} else {
		if (mt_has_marks(mas->tree) && !mte_is_root(mas->node))
			lost = mas_set_parent_marks(mas, cp->mark[0]);

		mte_update_parents(mas, mas->node, lost, has);
	}

	mtree_range_walk(mas);
}

/*
 * mas_wr_entry_marks() - Union of marks overlapped between @l_wr_mas and
 * @r_wr_mas, walking up to their common ancestor for covered subtrees.
 */
static noinline u8 mas_wr_entry_marks(struct ma_wr_state *l_wr_mas,
		struct ma_wr_state *r_wr_mas)
{
	struct ma_state *mas = l_wr_mas->mas;
	struct maple_enode *l_enode = l_wr_mas->mas->node;
	struct maple_enode *r_enode = r_wr_mas->mas->node;
	unsigned char l_slot = l_wr_mas->mas->offset;
	unsigned char r_slot = r_wr_mas->offset_end;
	enum maple_type type;
	u8 *marks;
	u8 ret = 0;

	if (!l_wr_mas->entry || !mt_has_marks(mas->tree))
		return 0;

	/* r_slot is exclusive; the entry at offset_end may start after last */
	if (r_wr_mas->r_min <= mas->last)
		r_slot++;

	while (mte_to_node(l_enode) != mte_to_node(r_enode)) {
		struct ma_parent lp, rp;

		type = mas_node_type(mas, l_enode);
		marks = ma_marks(mte_to_node(l_enode), type);
		ret |= ma_marks_union(marks, l_slot, mt_slots[type] - 1);

		if (r_slot) {
			type = mas_node_type(mas, r_enode);
			marks = ma_marks(mte_to_node(r_enode), type);
			ret |= ma_marks_union(marks, 0, r_slot - 1);
		}

		if (unlikely(!mas_load_parent(mas, l_enode, &lp) ||
			     !mas_load_parent(mas, r_enode, &rp)))
			break;

		l_slot = lp.slot + 1;
		r_slot = rp.slot;
		l_enode = mt_mk_node(lp.node, lp.type);
		r_enode = mt_mk_node(rp.node, rp.type);
	}

	if (l_slot < r_slot) {
		type = mas_node_type(mas, l_enode);
		marks = ma_marks(mte_to_node(l_enode), type);
		ret |= ma_marks_union(marks, l_slot, r_slot - 1);
	}

	return ret;
}

/*
 * cp_leaf_init() - Initialize a maple_copy node for the leaf level of a
 * spanning store
 * @cp: The maple copy node
 * @mas: The maple state
 * @l_wr_mas: The left write state of the spanning store
 * @r_wr_mas: The right write state of the spanning store
 */
static inline void cp_leaf_init(struct maple_copy *cp,
		struct ma_state *mas, struct ma_wr_state *l_wr_mas,
		struct ma_wr_state *r_wr_mas)
{
	bool has_marks = mt_has_marks(mas->tree);
	unsigned char end = 0;
	u8 *marks;

	/*
	 * WARNING: The use of RCU_INIT_POINTER() makes it extremely important
	 * to not expose the maple_copy node to any readers.  Exposure may
	 * result in buggy code when a compiler reorders the instructions.
	 */

	cp->height = 1;
	cp->min = l_wr_mas->r_min;
	/* Create entries to insert including split entries to left and right */
	if (l_wr_mas->content && l_wr_mas->r_max < mas->index) {
		/* Promoting past the entry on the ceiling: it is copied whole. */
		l_wr_mas->mas->offset++;
		cp->min = l_wr_mas->r_max + 1;
		if (l_wr_mas->entry && cp->min < mas->index) {
			end++;
			RCU_INIT_POINTER(cp->slot[0], NULL);
			cp->pivot[0] = mas->index - 1;
			cp->mark[0] = 0;
		}
	} else if (l_wr_mas->r_min < mas->index) {
		end++;
		RCU_INIT_POINTER(cp->slot[0], l_wr_mas->content);
		cp->pivot[0] = mas->index - 1;
		if (has_marks) {
			marks = ma_marks(l_wr_mas->node, l_wr_mas->type);
			cp->mark[0] = marks[l_wr_mas->mas->offset];
		}
	}
	RCU_INIT_POINTER(cp->slot[end], l_wr_mas->entry);
	cp->pivot[end] = mas->last;
	cp->mark[end] = has_marks ? mas_wr_entry_marks(l_wr_mas, r_wr_mas) : 0;

	if (r_wr_mas->end_piv > mas->last) {
		end++;
		RCU_INIT_POINTER(cp->slot[end],
				 r_wr_mas->slots[r_wr_mas->offset_end]);
		cp->pivot[end] = r_wr_mas->end_piv;
		if (has_marks) {
			marks = ma_marks(r_wr_mas->node, r_wr_mas->type);
			cp->mark[end] = marks[r_wr_mas->offset_end];
		}
	} else if (mas->last > mas_tree_max(mas) && mas->last != U64_MAX) {
		/* Promotion exposes NULL space above the store. */
		if (!l_wr_mas->entry) {
			cp->pivot[end] = U64_MAX;
		} else {
			end++;
			RCU_INIT_POINTER(cp->slot[end], NULL);
			cp->pivot[end] = U64_MAX;
			cp->mark[end] = 0;
		}
	}

	cp->max = cp->pivot[end];
	cp->end = end;
}

/*
 * cp_data_calc() - Calculate the size of the data (1 indexed).
 * @cp: The maple copy struct with the new data populated.
 * @l_wr_mas: The maple write state containing the data to the left of the write
 * @r_wr_mas: The maple write state containing the data to the right of the
 * write
 *
 * cp->data is a size (not indexed by 0).
 */
static inline void cp_data_calc(struct maple_copy *cp,
		struct ma_wr_state *l_wr_mas, struct ma_wr_state *r_wr_mas)
{

	/* A dense leaf counts a run of NULLs once, as its range leaf would. */
	if (unlikely(ma_is_dense(l_wr_mas->type)) && l_wr_mas == r_wr_mas) {
		struct ma_state *mas = l_wr_mas->mas;

		cp->data = ma_dense_count(mas->tree, l_wr_mas->slots, 0,
					  mas->max - mas->min);
		cp->data -= ma_dense_count(mas->tree, l_wr_mas->slots,
					   mas->offset, l_wr_mas->offset_end);
		cp->data += cp->end + 1;
		return;
	}

	/* Add 1 every time for the 0th element */
	cp->data = l_wr_mas->mas->offset;
	if (unlikely(ma_is_dense(l_wr_mas->type)) && cp->data)
		cp->data = ma_dense_count(l_wr_mas->mas->tree, l_wr_mas->slots,
					  0, l_wr_mas->mas->offset - 1);

	/* Add the new data and any partial overwrites */
	cp->data += cp->end + 1;
	/* Data from right (offset + 1 to end), +1 for zero */
	if (likely(!ma_is_dense(r_wr_mas->type)))
		cp->data += r_wr_mas->mas->end - r_wr_mas->offset_end;
	else if (r_wr_mas->offset_end < r_wr_mas->mas->end)
		cp->data += ma_dense_count(r_wr_mas->mas->tree, r_wr_mas->slots,
					   r_wr_mas->offset_end + 1,
					   r_wr_mas->mas->end);
}

/* The entries in @mas->node, as a range node would count them. */
static inline unsigned char mas_data_count(struct ma_state *mas)
{
	enum maple_type type = mas_node_type(mas, mas->node);

	if (unlikely(ma_is_dense(type)))
		return ma_dense_count(mas->tree, ma_slots(mas_mn(mas), type),
				      0, mas->max - mas->min);

	return mas->end + 1;
}

/*
 * spanning_data() - Calculate the @cp data and populate @sib if insufficient
 * @cp: The maple copy node
 * @l_wr_mas: The left write maple state
 * @r_wr_mas: The right write maple state
 * @sib: The maple state of the sibling.
 *
 * Note: @cp->data is a size and not indexed by 0. @sib->end may be set to 0 to
 * indicate it will not be used.
 */
static inline void spanning_data(struct maple_copy *cp,
		struct ma_wr_state *l_wr_mas, struct ma_wr_state *r_wr_mas,
		struct ma_state *sib)
{
	enum maple_type type = r_wr_mas->type;

	if (unlikely(ma_is_dense(type)))
		type = mt_leaf_type(r_wr_mas->mas->tree);

	/* The data is born to the width of its range: that minimum applies. */
	type = node_born_type(type, r_wr_mas->mas->max - l_wr_mas->mas->min);
	cp_data_calc(cp, l_wr_mas, r_wr_mas);
	if (((l_wr_mas->mas->min != 0) ||
	     (r_wr_mas->mas->max != mas_tree_max(r_wr_mas->mas))) &&
	    (cp->data <= mt_min_slots[type])) {
		spanning_sib(l_wr_mas, r_wr_mas, sib);
		cp->data += mas_data_count(sib);
	} else {
		sib->end = 0;
	}
}

/* cp_src_min() - Derive the minimum index of copy source @s. */
static inline u64 cp_src_min(struct maple_copy *cp, unsigned char s, u64 index)
{
	struct maple_node *node = cp->src[s].node;
	enum maple_type type = cp->src[s].mt;
	unsigned char start = cp->src[s].start;

	if (type == maple_copy)
		return 0;

	if (ma_is_dense(type))
		return index - start;

	if (!start)
		return index;

	return index - ma_delta(node, type, start - 1) - 1;
}

/* A position in the entries of the sources, taken in order. */
struct cp_iter {
	u64 next;		/* The first index of the next entry */
	struct ma_layout l;	/* The source's arrays and range */
	unsigned char s;	/* The source */
	unsigned char offset;	/* The offset in the source */
};

/* Start @it at the first entry of the sources. */
static void cp_iter_start(struct cp_iter *it, struct maple_copy *cp, u64 min)
{
	it->next = min;
	it->s = 0;
	it->offset = cp->src[0].start;
	ma_layout_of(&it->l, cp->src[0].node, cp->src[0].mt);
	it->l.min = cp_src_min(cp, 0, min);
	it->l.max = cp->src[0].max;
}

/*
 * cp_iter_next() - Step over the next entry of the sources.
 * @cp: The maple copy node
 * @mt: The maple tree
 * @it: The position
 * @null: Set if the entry is a NULL
 *
 * A run of NULLs in a dense source is one entry.
 *
 * Return: The last index of the entry.
 */
static __always_inline u64 cp_iter_next(struct maple_copy *cp,
		struct maple_tree *mt, struct cp_iter *it, bool *null)
{
	void __rcu **slots = ma_layout_slots(&it->l);
	unsigned char end = cp->src[it->s].end;
	u64 last;

	*null = !mt_slot_locked(mt, slots, it->offset);
	if (ma_is_dense(it->l.t.type)) {
		last = it->next;
		while (*null && it->offset < end &&
		       !mt_slot_locked(mt, slots, it->offset + 1)) {
			it->offset++;
			last++;
		}
	} else if (it->offset < end) {
		last = ma_layout_pivot(&it->l, it->offset);
	} else {
		last = it->l.max;
	}

	it->next = last + 1;
	if (it->offset++ == end && ++it->s < cp->s_count) {
		it->offset = cp->src[it->s].start;
		ma_layout_of(&it->l, cp->src[it->s].node, cp->src[it->s].mt);
		it->l.min = cp_src_min(cp, it->s, it->next);
		it->l.max = cp->src[it->s].max;
	}

	return last;
}

/*
 * cp_dense_ends() - Quick bound check for whether leading or trailing entries
 * can fit in a dense leaf.
 */
static noinline bool cp_dense_ends(struct maple_copy *cp, u64 min,
		unsigned char cap, unsigned char slots)
{
	u64 last_max = cp->src[cp->s_count - 1].max;
	unsigned char need = cap;
	int s;

	if (last_max - min < slots)
		return true;

	for (s = 0; s < cp->s_count; s++) {
		typeof(cp->src[0]) *src = &cp->src[s];
		unsigned char n;

		if (ma_is_dense(src->mt))
			return true;

		n = src->end - src->start + 1;
		if (need < n) {
			unsigned char off = src->start + need;
			u64 s_min = s ? cp->src[s - 1].max + 1 : min;
			u64 piv;

			if (off == src->end)
				piv = src->max;
			else
				piv = ma_pivot(src->node, src->mt, off,
					       cp_src_min(cp, s, s_min));
			if (piv - min < slots)
				return true;
			break;
		}
		if (src->max - min >= slots)
			break;
		need -= n;
	}

	need = cap;
	for (s = cp->s_count - 1; s >= 0; s--) {
		typeof(cp->src[0]) *src = &cp->src[s];
		u64 s_min = s ? cp->src[s - 1].max + 1 : min;
		unsigned char n;

		if (ma_is_dense(src->mt))
			return true;

		n = src->end - src->start + 1;
		if (need < n) {
			unsigned char off = src->end - need;
			u64 piv;

			if (off == src->start)
				piv = s_min;
			else
				piv = ma_pivot(src->node, src->mt, off - 1,
					       cp_src_min(cp, s, s_min)) + 1;
			return last_max - piv < slots;
		}
		if (last_max - s_min >= slots)
			return false;
		need -= n;
	}

	return false;
}

static inline bool cp_entry_is_null(struct maple_copy *cp,
		struct maple_tree *mt, unsigned char off)
{
	unsigned char s, n;

	for (s = 0; s < cp->s_count; s++) {
		if (unlikely(ma_is_dense(cp->src[s].mt))) {
			void __rcu **slots = ma_slots(cp->src[s].node,
						      cp->src[s].mt);
			unsigned char i;

			for (i = cp->src[s].start; i <= cp->src[s].end; i++) {
				bool null = !mt_slot_locked(mt, slots, i);

				if (!off--)
					return null;
				while (null && i < cp->src[s].end &&
				       !mt_slot_locked(mt, slots, i + 1))
					i++;
			}
			continue;
		}

		n = cp->src[s].end - cp->src[s].start + 1;
		if (off < n)
			return !mt_slot_locked(mt, ma_slots(cp->src[s].node,
							    cp->src[s].mt),
					       cp->src[s].start + off);

		off -= n;
	}

	return false;
}

/*
 * dst_size_dense() - Size destination leaves using dense leaves at the ends
 * when they hold more entries than a range leaf.
 *
 * Return: true if dense layouts apply, false to fall back to range leaves.
 */
static noinline bool dst_size_dense(struct maple_copy *cp, struct ma_state *mas,
		enum maple_type mt, u64 min, unsigned char lead32,
		unsigned char trail32, bool erase)
{
	enum maple_type dense = mt_dense_type(mas->tree);
	enum maple_type mt32 = node_born_type(mt, 0);
	unsigned char slots = mt_slots[dense];
	/* A range leaf is left with room to lose an entry. */
	int low = mt_min_slots[mt] + 2;
	int cap = mt_slots[mt];
	/* A dense group is within 4G of its end: it would be a 32-bit leaf. */
	int cap32 = mt_slots[mt32];
	int low32 = mt_min_slots[mt32] + 1;
	int data = cp->data;
	int lead = 0, trail, a, b, r;
	struct cp_iter head, tail;
	unsigned char k, t = 0;
	bool leading = true;
	u64 first, last;
	bool null;

	cp_iter_start(&head, cp, min);
	tail = head;
	for (k = 0; k < cp->data; k++) {
		first = head.next;
		last = cp_iter_next(cp, mas->tree, &head, &null);
		if (!null && first != last) {
			/* A range of a value ends both candidates. */
			leading = false;
			tail = head;
			t = k + 1;
			continue;
		}

		if (leading && last - min < slots)
			lead = k + 1;
		else
			leading = false;

		while (t <= k && last - tail.next >= slots) {
			cp_iter_next(cp, mas->tree, &tail, &null);
			t++;
		}
	}
	trail = data - t;

	cp->d_count = 1;
	if (lead == data) {
		cp->dst[0].mt = dense;
		cp->dst[0].size = data;
		return true;
	}

	/* Range leaf within 4G of its end uses 32-bit capacity. */
	cp->d_count = 2;
	a = min(lead, data - low);
	if (a > cap32 && data - a <= (data - a <= trail32 ? cap32 : cap)) {
		int rcap = (data - a <= trail32) ?
			   min_t(int, trail32, cap32) : cap;

		/* Pack range leaf on erase; shift off NULL on insert. */
		if (erase && rcap > low) {
			int target = data - rcap;

			if (target <= cap32 && target >= low32) {
				cp->dst[0].size = target;
				cp->dst[1].size = data - target;
				return true;
			}
			a = clamp(target, cap32 + 1, a);
		} else if (cp_entry_is_null(cp, mas->tree, a) &&
			   a > cap32 + 1 && data - a < rcap) {
			a--;
		}
		cp->dst[0].mt = dense;
		cp->dst[0].size = a;
		cp->dst[1].size = data - a;
		return true;
	}

	b = min(trail, data - low);
	if (b > cap32 && data - b <= (data - b <= lead32 ? cap32 : cap)) {
		int lcap = (data - b <= lead32) ?
			   min_t(int, lead32, cap32) : cap;

		if (erase && lcap > low) {
			int target = data - lcap;

			if (target <= cap32 && target >= low32) {
				cp->dst[0].size = data - target;
				cp->dst[1].size = target;
				return true;
			}
			b = clamp(target, cap32 + 1, b);
		} else if (cp_entry_is_null(cp, mas->tree, data - b - 1) &&
			   b > cap32 + 1 && data - b < lcap) {
			b--;
		}
		cp->dst[1].mt = dense;
		cp->dst[0].size = data - b;
		cp->dst[1].size = b;
		return true;
	}

	a = min(lead, data - cap32 - 1);
	if (a > cap32 && data - a <= trail) {
		cp->dst[0].mt = dense;
		cp->dst[1].mt = dense;
		cp->dst[0].size = a;
		cp->dst[1].size = data - a;
		return true;
	}

	if (data <= 2 * cap)
		return false;

	cp->d_count = 3;
	a = min(lead, data - low - cap32 - 1);
	b = min(trail, data - a - low);
	r = data - a - b;
	if (a > cap32 && b > cap32 && r <= cap) {
		cp->dst[0].mt = dense;
		cp->dst[2].mt = dense;
		cp->dst[0].size = a;
		cp->dst[1].size = r;
		cp->dst[2].size = b;
		return true;
	}

	a = min(lead, data - 2 * low);
	r = data - a;
	if (a > cap32 && r <= 2 * cap) {
		cp->dst[0].mt = dense;
		cp->dst[0].size = a;
		cp->dst[1].size = (r + 1) / 2;
		cp->dst[2].size = r / 2;
		return true;
	}

	b = min(trail, data - 2 * low);
	r = data - b;
	if (b > cap32 && r <= 2 * cap) {
		cp->dst[2].mt = dense;
		cp->dst[0].size = (r + 1) / 2;
		cp->dst[1].size = r / 2;
		cp->dst[2].size = b;
		return true;
	}

	return false;
}

/* cp_data_null() - True if entry @off across the non-dense sources is NULL. */
static inline bool cp_data_null(struct maple_copy *cp, struct maple_tree *mt,
		unsigned char off)
{
	unsigned char s, n;

	for (s = 0; s < cp->s_count; s++) {
		if (unlikely(ma_is_dense(cp->src[s].mt)))
			return false;

		n = cp->src[s].end - cp->src[s].start + 1;
		if (off < n)
			return !mt_slot_locked(mt, ma_slots(cp->src[s].node,
							   cp->src[s].mt),
					       cp->src[s].start + off);

		off -= n;
	}

	return false;
}

static noinline void cp_ends_32b_dense(struct maple_copy *cp,
		struct maple_tree *mt, u64 min,
		unsigned char *lead, unsigned char *trail)
{
	u64 max = cp->src[cp->s_count - 1].max;
	struct cp_iter it;
	unsigned char k;
	u64 first, last;
	bool null;

	*lead = 0;
	*trail = 0;
	cp_iter_start(&it, cp, min);
	for (k = 0; k < cp->data; k++) {
		first = it.next;
		last = cp_iter_next(cp, mt, &it, &null);
		if (last - min <= U32_MAX)
			*lead = k + 1;
		else if (*trail)
			break;

		if (!*trail && first >= max - U32_MAX)
			*trail = cp->data - k;
	}
}

/*
 * cp_ends_32b() - Count leading and trailing entries fitting within 4G spans.
 */
static noinline void cp_ends_32b(struct maple_copy *cp, struct maple_tree *mt, u64 min,
		unsigned char *lead, unsigned char *trail)
{
	u64 max = cp->src[cp->s_count - 1].max;
	u64 hi = max - U32_MAX;
	unsigned char l = 0, t = 0;
	int s;

	for (s = 0; s < cp->s_count; s++) {
		typeof(cp->src[0]) *src = &cp->src[s];
		u64 s_min;
		unsigned char off;

		if (unlikely(ma_is_dense(src->mt))) {
			cp_ends_32b_dense(cp, mt, min, lead, trail);
			return;
		}
		if (src->max - min <= U32_MAX) {
			l += src->end - src->start + 1;
			continue;
		}
		s_min = cp_src_min(cp, s, s ? cp->src[s - 1].max + 1 : min);
		for (off = src->start; off < src->end; off++) {
			if (ma_pivot(src->node, src->mt, off, s_min) - min >
			    U32_MAX)
				break;
			l++;
		}
		break;
	}

	for (s = cp->s_count - 1; s >= 0; s--) {
		typeof(cp->src[0]) *src = &cp->src[s];
		u64 first = s ? cp->src[s - 1].max + 1 : min;
		u64 s_min;
		unsigned char off;

		if (unlikely(ma_is_dense(src->mt))) {
			cp_ends_32b_dense(cp, mt, min, lead, trail);
			return;
		}
		if (first >= hi) {
			t += src->end - src->start + 1;
			continue;
		}
		s_min = cp_src_min(cp, s, first);
		for (off = src->end; off > src->start; off--) {
			if (ma_pivot(src->node, src->mt, off - 1, s_min) + 1 <
			    hi)
				break;
			t++;
		}
		break;
	}

	*lead = l;
	*trail = t;
}

/*
 * cp_span() - The range of entries @from to @to of the data, across the
 * sources.
 */
static u64 cp_span(struct maple_copy *cp, struct maple_tree *mt, u64 min,
		unsigned char from, unsigned char to)
{
	struct cp_iter it;
	u64 first, last;
	unsigned char k;
	bool null;

	cp_iter_start(&it, cp, min);
	for (k = 0; k < from; k++)
		cp_iter_next(cp, mt, &it, &null);

	first = it.next;
	do
		last = cp_iter_next(cp, mt, &it, &null);
	while (++k <= to);

	return last - first;
}

/*
 * dst_size_wide() - Size destinations spanning > 4G with 32-bit end nodes
 * where they hold more than the 32-bit minimum.
 *
 * Return: true if sized, false to fall back to uniform 64-bit sizing.
 */
static noinline bool dst_size_wide(struct maple_copy *cp, struct ma_state *mas,
		enum maple_type mt, u64 min, unsigned char lead32,
		unsigned char trail32, bool erase)
{
	enum maple_type mt32 = node_born_type(mt, 0);
	bool mid32;
	int low32 = mt_min_slots[mt32] + 1;
	int low = mt_min_slots[mt] + 1;
	int cap = mt_slots[mt];
	int data = cp->data;
	bool two = false;
	int a, b, m, i;

	a = min_t(int, lead32, mt_slots[mt32] - 1);
	b = min_t(int, trail32, mt_slots[mt32] - 1);
	if (a < low32)
		a = 0;
	if (b < low32)
		b = 0;

	if (a + b >= data && data >= 2 * low32) {
		a = clamp((data + 1) / 2, max(data - b, low32),
			  min(a, data - low32));
		b = data - a;
		m = 0;
	} else if (a && b && data > 2 * cap && data >= 2 * low32 + low &&
		   a + b >= data - cap) {
		m = max(low, data - a - b);
		if (a >= b) {
			a = max(data - m - b, low32);
			b = data - m - a;
		} else {
			b = max(data - m - a, low32);
			a = data - m - b;
		}
	} else {
		bool left = a >= b;
		int end = left ? a : b;

		if (!end)
			return false;

		end = min(end, data - low);
		m = data - end;
		if (m > cap && data > 2 * cap) {
			end = min(end, data - 2 * low);
			m = data - end;
			two = true;
		}
		if (end < low32 || m > (two ? 2 : 1) * cap)
			return false;

		if (!two) {
			if (erase && ma_is_leaf(mt)) {
				int lo = max(data - cap, low);

				/* Pack the shrinking 64-bit leaf on erase. */
				if (end > lo) {
					end = lo;
					m = data - end;
				}
			} else {
				/* Balance 32-bit and 64-bit headroom. */
				int target = (data + mt_slots[mt32] - cap) / 2;

				end = clamp(target, max(data - cap, low32),
					    end);
				m = data - end;
			}
		}

		if (!two && ma_is_leaf(mt)) {
			int lim = left ? a : b;
			int split = left ? end : m;

			/* Keep > 4G gap with its adjacent entry. */
			if (cp_entry_is_null(cp, mas->tree, split) ||
			    cp_entry_is_null(cp, mas->tree, split - 1)) {
				if (m < cap - (!erase) && end > low) {
					end--;
					m++;
				} else if (end < lim && m > low) {
					end++;
					m--;
				}
			}
		}

		a = left ? end : 0;
		b = left ? 0 : end;
	}

	if (!m)
		mid32 = false;
	else if (!b)
		mid32 = m <= trail32;
	else if (!a)
		mid32 = m <= lead32;
	else
		mid32 = cp_span(cp, mas->tree, min, a, data - b - 1) <= U32_MAX;
	i = 0;
	if (a) {
		cp->dst[i].mt = a <= lead32 && a >= low32 ? mt32 : mt;
		cp->dst[i++].size = a;
	}
	if (two) {
		cp->dst[i].mt = mid32 && (m + 1) / 2 > mt_min_slots[mt32] ?
				mt32 : mt;
		cp->dst[i++].size = (m + 1) / 2;
		cp->dst[i].mt = mid32 && m / 2 > mt_min_slots[mt32] ? mt32 : mt;
		cp->dst[i++].size = m / 2;
	} else if (m) {
		cp->dst[i].mt = mid32 && m > mt_min_slots[mt32] ? mt32 : mt;
		cp->dst[i++].size = m;
	}
	if (b) {
		cp->dst[i].mt = b <= trail32 && b >= low32 ? mt32 : mt;
		cp->dst[i++].size = b;
	}
	cp->d_count = i;
	return true;
}

/*
 * dst_setup() - Size destination nodes and select 32-bit, 64-bit, or dense
 * node types for @cp.
 */
static inline
void dst_setup(struct maple_copy *cp, struct ma_state *mas, enum maple_type mt,
		u64 min, bool erase, bool merging)
{
	enum maple_type mt64, mt32;
	unsigned char lead32, trail32;
	bool src32;
	unsigned char i, n;

	/* A dense leaf is rebuilt from the range leaf type of the tree. */
	if (unlikely(ma_is_dense(mt)))
		mt = mt_leaf_type(mas->tree);

	/* Only dst_size_dense() makes a destination dense. */
	cp->dst[0].mt = cp->dst[1].mt = cp->dst[2].mt = mt;
	mt64 = node_transition_type(mt);
	mt32 = node_born_type(mt64, 0);
	/* cp->data is 1-based; size by span and keep source width if 32b. */
	if (cp->src[cp->s_count - 1].max - min <= U32_MAX) {
		lead32 = trail32 = cp->data;
		mt = mt32;
	} else {
		lead32 = trail32 = 0;
		mt = mt64;
	}

	/* Widths only stay as they are when the whole write is 32-bit. */
	src32 = mt == mt32;
	for (i = 0; src32 && i < cp->s_count; i++) {
		if (cp->src[i].mt != maple_copy && !node_is_32b(cp->src[i].mt))
			src32 = false;
	}

	if (cp->data <= mt_slots[mt]) {
		unsigned char keep_min = erase ?
			(ma_is_leaf(mt) ? mt_pivots[mt] : mt_slots[mt]) :
			2 * (mt_min_slots[mt] + 1);
		bool keep_two = merging && cp->data >= keep_min;
		bool rcu_packed = ma_is_leaf(mt) &&
				  mas->store_type == wr_split_store &&
				  mt_in_rcu(mas->tree) &&
				  cp->data >= mt_pivots[mt];

		if (keep_two || rcu_packed) {
			cp->split = (cp->data - 1) / 2;
			cp->d_count = 2;
			if (ma_is_leaf(mt) && cp->split > mt_min_slots[mt] &&
			    cp->data - cp->split < mt_slots[mt] &&
			    (cp_data_null(cp, mas->tree, cp->split) ||
			     (mt == mt64 &&
			      cp_data_null(cp, mas->tree, cp->split + 1))))
				cp->split--;
			goto node_setup;
		}
		cp->split = cp->data - 1;
		cp->d_count = 1;
		if (!min && !mas->root_64b &&
		    cp->src[cp->s_count - 1].max == U32_MAX)
			src32 = true;
		goto node_setup;
	}

	if (mt == mt64)
		cp_ends_32b(cp, mas->tree, min, &lead32, &trail32);

	if (ma_is_leaf(mt)) {
		unsigned char slots = mt_slots[mt_dense_type(mas->tree)];

		if ((cp->data > mt_slots[mt32] + mt_min_slots[mt] + 2 ||
		     cp->src[cp->s_count - 1].max - min < slots) &&
		    cp_dense_ends(cp, min, mt_slots[mt32], slots) &&
		    dst_size_dense(cp, mas, mt, min, lead32, trail32, erase))
			goto widths;
	}

	if (mt == mt64) {
		unsigned char low32 = mt_min_slots[mt32] + 1;
		unsigned char half = (cp->data + 1) / 2;
		unsigned char need32 = (erase || cp->data > 2 * mt_slots[mt]) ?
				       low32 : max(low32, half);

		if ((lead32 >= need32 || trail32 >= need32) &&
		    dst_size_wide(cp, mas, mt, min, lead32, trail32, erase))
			return;
	}

	cp->split = (cp->data - 1) / 2;
	cp->d_count = 2;
	if (cp->data <= mt_slots[mt] * 2) {
		/*
		 * A NULL on the split goes right while the right node keeps
		 * spare room, as when none could end a node: a fill towards
		 * lower indexes writes left of it and keeps the slot.  On a
		 * wide leaf spanning >4G, keep the entry before a midpoint
		 * NULL in the right leaf too so growing up into the gap stays
		 * in-leaf without packing the right node full.
		 */
		if (cp->data - cp->split < mt_slots[mt]) {
			if (cp_data_null(cp, mas->tree, cp->split)) {
				if (mt == mt64 && ma_is_leaf(mt) &&
				    cp->split >= mt_min_slots[mt] + 2 &&
				    cp->data - (cp->split - 1) < mt_slots[mt])
					cp->split -= 2;
				else
					cp->split--;
			} else if (mt == mt64 && ma_is_leaf(mt) &&
				   cp->split > mt_min_slots[mt] &&
				   cp_data_null(cp, mas->tree, cp->split + 1)) {
				cp->split--;
			}
		}
		goto node_setup;
	}

	/* Collapse from dense over 2*slots+1 cannot use dense: 3-way split. */
	if (cp->data > 2 * mt_slots[mt] + 1) {
		WARN_ON_ONCE(cp->data > 3 * mt_slots[mt]);
		cp->d_count = 3;
		cp->dst[0].size = (cp->data + 2) / 3;
		cp->dst[1].size = (cp->data + 1) / 3;
		cp->dst[2].size = cp->data / 3;
		goto widths;
	}

	/*
	 * 3-way only happens on a triple-split spanning store of two full
	 * same-type nodes, so cp->data == 2 * mt_slots[mt] + 1.  Fill the left
	 * two, land the right on min.
	 */
	cp->split = (2 * mt_slots[mt] - mt_min_slots[mt]) / 2 - 1;
	cp->d_count = 3;

node_setup:
	for (i = 0; i < cp->d_count - 1; i++)
		cp->dst[i].size = cp->split + 1;
	cp->dst[i].size = cp->data - i * (cp->split + 1);

widths:
	n = 0;
	for (i = 0; i < cp->d_count; i++) {
		unsigned char size = cp->dst[i].size;

		n += size;
		/* Within 4G of its end of the data, with its own minimum. */
		if (likely(!ma_is_dense(cp->dst[i].mt)))
			cp->dst[i].mt = ((n <= lead32 ||
					  n - size >= cp->data - trail32) &&
					 (src32 || size > mt_min_slots[mt32])) ?
					mt32 : mt64;
	}
}

static inline void append_mas_cp(struct maple_copy *cp,
	struct ma_state *mas, unsigned char start, unsigned char end)
{
	struct maple_node *node;
	enum maple_type mt;
	unsigned char count;

	count = cp->s_count;
	node = mas_mn(mas);
	mt = mas_node_type(mas, mas->node);
	cp->src[count].node = node;
	cp->src[count].mt = mt;
	if (mas->end <= end)
		cp->src[count].max = mas->max;
	else
		cp->src[count].max = ma_pivot(node, mt, end, mas->min);

	cp->src[count].start = start;
	cp->src[count].end = end;
	cp->s_count++;
}

static inline void append_wr_mas_cp(struct maple_copy *cp,
	struct ma_wr_state *wr_mas, unsigned char start, unsigned char end)
{
	unsigned char count;

	count = cp->s_count;
	cp->src[count].node = wr_mas->node;
	cp->src[count].mt = wr_mas->type;
	if (wr_mas->mas->end <= end)
		cp->src[count].max = wr_mas->mas->max;
	else if (unlikely(ma_is_dense(wr_mas->type)))
		cp->src[count].max = wr_mas->mas->min + end;
	else
		cp->src[count].max = wr_piv(wr_mas, end);

	cp->src[count].start = start;
	cp->src[count].end = end;
	cp->s_count++;
}

static inline void init_cp_src(struct maple_copy *cp)
{
	cp->src[cp->s_count].node = ma_mnode_ptr(cp);
	cp->src[cp->s_count].mt = maple_copy;
	cp->src[cp->s_count].max = cp->max;
	cp->src[cp->s_count].start = 0;
	cp->src[cp->s_count].end = cp->end;
	cp->s_count++;
}

/*
 * multi_src_setup() - Set the @cp node up with multiple sources to copy from.
 * @cp: The maple copy node
 * @l_wr_mas: The left write maple state
 * @r_wr_mas: The right write maple state
 * @sib: The sibling maple state
 *
 * Note: @sib->end == 0 indicates no sibling will be used.
 */
static inline
void multi_src_setup(struct maple_copy *cp, struct ma_wr_state *l_wr_mas,
		struct ma_wr_state *r_wr_mas, struct ma_state *sib)
{
	cp->s_count = 0;
	if (sib->end && sib->max < l_wr_mas->mas->min)
		append_mas_cp(cp, sib, 0, sib->end);

	/* Copy left 0 - offset */
	if (l_wr_mas->mas->offset) {
		unsigned char off = l_wr_mas->mas->offset - 1;

		append_wr_mas_cp(cp, l_wr_mas, 0, off);
		cp->src[cp->s_count - 1].max = cp->min - 1;
	}

	init_cp_src(cp);

	/* Copy right either from offset or offset + 1 pending on r_max */
	if (r_wr_mas->mas->end != r_wr_mas->offset_end)
		append_wr_mas_cp(cp, r_wr_mas, r_wr_mas->offset_end + 1,
			       r_wr_mas->mas->end);

	if (sib->end && sib->min > r_wr_mas->mas->max)
		append_mas_cp(cp, sib, 0, sib->end);
}

/*
 * node_to_dense() - Expand singletons/NULLs from range @s to zeroed dense @d.
 * Return: The last index copied.
 */
static noinline u64 node_to_dense(struct ma_state *mas,
		const struct ma_layout *s, unsigned char start,
		unsigned char size, u64 index, const struct ma_layout *d)
{
	void __rcu **s_slots = ma_layout_slots(s);
	void __rcu **d_slots = ma_layout_slots(d);
	u64 last = index;
	void *entry;

	for (; size; size--, start++) {
		if (start < s->t.pivots)
			last = ma_layout_pivot(s, start);
		else
			last = s->max;

		entry = mas_slot_locked(mas, s_slots, start);
		if (entry) {
			RCU_INIT_POINTER(d_slots[index - d->min], entry);
			if (d->t.mark && s->t.mark)
				ma_layout_marks(d)[index - d->min] =
					ma_layout_marks(s)[start];
		}

		index = last + 1;
	}

	return last;
}

/* What a copy from a dense leaf made: a run of NULLs is one entry. */
struct dense_copied {
	u64 max;		/* The last index copied */
	unsigned char size;	/* The entries */
};

/* dense_to_node() - Pack slots/NULL-runs from dense @s into range node @d. */
static noinline struct dense_copied dense_to_node(struct ma_state *mas,
		const struct ma_layout *s, unsigned char start, unsigned char room,
		unsigned char s_end, u64 index, const struct ma_layout *d,
		unsigned char d_start)
{
	void __rcu **s_slots = ma_layout_slots(s);
	void __rcu **d_slots = ma_layout_slots(d);
	struct dense_copied c = { .size = 0 };
	u8 *s_marks, *d_marks;
	void *entry;

	s_marks = s->t.mark ? ma_layout_marks(s) : NULL;
	d_marks = d->t.mark ? ma_layout_marks(d) : NULL;
	for (; room && start <= s_end; room--, start++, d_start++, index++) {
		entry = mas_slot_locked(mas, s_slots, start);
		if (d_marks)
			d_marks[d_start] = entry && s_marks ? s_marks[start] : 0;

		while (!entry && start < s_end &&
		       !mas_slot_locked(mas, s_slots, start + 1)) {
			start++;
			index++;
		}

		RCU_INIT_POINTER(d_slots[d_start], entry);
		if (d_start < d->t.pivots)
			ma_layout_set_pivot(d, d_start, index);
		c.size++;
	}

	c.max = index - 1;
	return c;
}

/* dense_to_dense() - Copy entries from dense @s to zeroed dense @d. */
static noinline struct dense_copied dense_to_dense(struct ma_state *mas,
		const struct ma_layout *s, unsigned char start, unsigned char room,
		unsigned char s_end, u64 index, const struct ma_layout *d)
{
	void __rcu **s_slots = ma_layout_slots(s);
	void __rcu **d_slots = ma_layout_slots(d);
	struct dense_copied c = { .size = 0 };
	void *entry;

	for (; room && start <= s_end; room--, start++, index++) {
		entry = mas_slot_locked(mas, s_slots, start);
		c.size++;
		if (!entry) {
			while (start < s_end &&
			       !mas_slot_locked(mas, s_slots, start + 1)) {
				start++;
				index++;
			}
			continue;
		}

		RCU_INIT_POINTER(d_slots[index - d->min], entry);
		if (s->t.mark)
			ma_layout_marks(d)[index - d->min] =
				ma_layout_marks(s)[start];
	}

	c.max = index - 1;
	return c;
}

static inline void dense_init(const struct ma_layout *l)
{
	memset(ma_layout_slots(l), 0, mt_slots[l->t.type] * sizeof(void *));
	if (l->t.mark)
		memset(ma_layout_marks(l), 0,
		       mt_slots[l->t.type] * sizeof(u8));
}

static inline void cp_dst_finalise(struct maple_tree *mt,
		const struct ma_layout *l, unsigned char count, u64 max)
{
	if (unlikely(ma_is_dense(l->t.type)))
		return;
	ma_finalise(l, count);
}

static inline
void cp_data_write(struct maple_copy *cp, struct ma_state *mas, u64 min)
{
	struct ma_layout sl, dl;
	unsigned char s, d;
	unsigned char dst_offset;
	unsigned char data_offset;
	unsigned char src_end, s_offset;
	u64 d_max;
	unsigned char dst_size;
	enum maple_type s_mt, d_mt;

	data_offset = 0;
	s = d = 0;
	/* Readability help */
	s_offset = cp->src[s].start;
	src_end = cp->src[s].end;
	s_mt = cp->src[s].mt;
	ma_layout_of(&sl, cp->src[s].node, s_mt);
	sl.min = cp_src_min(cp, s, min);
	sl.max = cp->src[s].max;
	d_mt = cp->dst[d].mt;
	do {
		dst_offset = 0;
		d_max = 0;
		d_mt = cp->dst[d].mt;
		dst_size = cp->dst[d].size;
		/* The sizing may be tried and undone, so the node is taken here. */
		cp->dst[d].node = ma_mnode_ptr(mas_pop_node(mas));
		ma_layout_of(&dl, cp->dst[d].node, d_mt);
		dl.min = min;
		if (unlikely(ma_is_dense(d_mt)))
			dense_init(&dl);

		while (dst_size) {
			unsigned char size, used;

			if (likely(!ma_is_dense(s_mt))) {
				size = src_end - s_offset + 1;
				if (size > dst_size)
					size = dst_size;

				if (likely(!ma_is_dense(d_mt)))
					d_max = node_copy(mas, &sl, s_offset,
							  size, &dl, dst_offset);
				else
					d_max = node_to_dense(mas, &sl, s_offset,
							      size, min, &dl);

				used = size;
			} else {
				struct dense_copied c;

				if (ma_is_dense(d_mt))
					c = dense_to_dense(mas, &sl, s_offset,
							   dst_size, src_end,
							   min, &dl);
				else
					c = dense_to_node(mas, &sl, s_offset,
							  dst_size, src_end,
							  min, &dl, dst_offset);

				d_max = c.max;
				size = c.size;
				/* A dense source is one slot an index. */
				used = d_max - min + 1;
			}

			min = d_max + 1;
			dst_offset += size;
			s_offset += used;
			if (s_offset > src_end) {
				/* This source is exhausted */
				s++;
				if (s >= cp->s_count) {
					cp->dst[d].max = d_max;
					cp_dst_finalise(mas->tree, &dl,
							dst_offset, d_max);
					return;
				}
				s_offset = cp->src[s].start;
				src_end = cp->src[s].end;
				s_mt = cp->src[s].mt;
				ma_layout_of(&sl, cp->src[s].node, s_mt);
				sl.min = cp_src_min(cp, s, min);
				sl.max = cp->src[s].max;
			}

			dst_size -= size;
			data_offset += size;
		}

		cp->dst[d].max = d_max;
		cp_dst_finalise(mas->tree, &dl, dst_offset, d_max);
		++d; /* Next destination */
		if (d >= cp->d_count) {
			WARN_ON(data_offset < cp->data);
			return;
		}

		if (d == cp->d_count - 1)
			cp->dst[d].size = cp->data - data_offset;

	} while (data_offset <= cp->data);
}

/*
 * cp_dst_to_slots() - Migrate the maple copy destination to the maple copy
 * slots
 * @cp: The maple copy node
 * @min: The minimal value represented
 * @max: The maximum value represented
 * @mas: The maple state
 */
static inline void cp_dst_to_slots(struct maple_copy *cp, u64 min,
		u64 max, struct ma_state *mas)
{
	unsigned char d;
	bool alloc = mt_is_alloc(mas->tree);
	u64 slot_min = min;
	bool has;

	for (d = 0; d < cp->d_count; d++) {
		struct maple_node *mn = cp->dst[d].node;
		enum maple_type mt = cp->dst[d].mt;
		u64 slot_max = cp->dst[d].max;
		struct maple_enode *enode = mt_mk_node(mn, mt);

		cp->pivot[d] = slot_max;
		/* An alloc node's gap gives its NULL bit; others ask slots. */
		if (alloc) {
			if (ma_is_leaf(mt))
				cp->gap[d] = ma_leaf_max_gap(mn, mt, slot_min,
							     slot_max,
							     ma_slots(mn, mt));
			else
				cp->gap[d] = ma_gap(mn, mt, ma_meta_gap(mn, mt));
			has = cp->gap[d] > 0;
		} else {
			if (mt_has_marks(mas->tree))
				cp->mark[d] = ma_marks_for_parent(mn, mt);

			has = ma_has_null(mas->tree, mn, mt, slot_min, slot_max);
		}
		if (has)
			enode = mte_set_null(enode);
		/*
		 * Warning, see cp_leaf_init() comment and rcu_assign_pointer()
		 * documentation.  Since these are new nodes, there are no
		 * read-side operations that can view them until they are
		 * inserted into the tree after an rcu_assign_pointer() call.
		 */
		RCU_INIT_POINTER(cp->slot[d], (void *)enode);
		slot_min = slot_max + 1;
	}

	cp->end = cp->d_count - 1;
	cp->min = min;
	cp->max = max;
}

static inline u64 cp_data_min(struct ma_state *mas, struct ma_state *sib)
{
	if (sib->end && sib->max < mas->min)
		return sib->min;

	return mas->min;
}

static inline void cp_size(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib)
{
	struct ma_state *mas = wr_mas->mas;

	multi_src_setup(cp, wr_mas, wr_mas, sib);
	dst_setup(cp, mas, wr_mas->type, cp_data_min(mas, sib), !wr_mas->entry,
		  sib->end != 0);
}

static inline bool cp_is_new_root(struct maple_copy *cp, struct ma_state *mas)
{
	/* Whole tree covers 0..ceiling; U64_MAX also promotes a 32-bit root. */
	u64 tree_max = mas->root_64b ? U64_MAX : U32_MAX;
	bool has;

	if (cp->min || (cp->max != U64_MAX && cp->max != tree_max))
		return false;

	if (cp->d_count != 1) {
		enum maple_type mt = mas_range_type(mas);
		struct maple_enode *enode;
		struct ma_layout sl, dl;

		cp->data = cp->d_count;
		cp->s_count = 0;
		init_cp_src(cp);
		/* A new root is born to the width of its data. */
		dst_setup(cp, mas, mt, cp->min, false, false);
		mt = cp->dst[0].mt;
		cp->dst[0].node = ma_mnode_ptr(mas_pop_node(mas));
		ma_layout_of(&sl, cp->src[0].node, maple_copy);
		sl.min = 0;
		sl.max = cp->max;
		ma_layout_of(&dl, cp->dst[0].node, mt);
		dl.min = 0;
		node_copy(mas, &sl, 0, cp->data, &dl, 0);
		ma_finalise(&dl, cp->end + 1);
		if (dl.t.gap)
			has = ma_layout_gap(&dl, ma_layout_meta(&dl)->gap) > 0;
		else
			has = ma_has_null(mas->tree, dl.node, mt, 0, cp->max);

		enode = mt_mk_node(dl.node, mt);
		if (has)
			enode = mte_set_null(enode);
		/*
		 * Warning, see cp_leaf_init() comment and rcu_assign_pointer()
		 * documentation.  Since this is a new root, there are no
		 * read-side operations that can view it until it is insert into
		 * the tree after an rcu_assign_pointer() call.
		 */
		RCU_INIT_POINTER(cp->slot[0], (void *)enode);
		cp->height++;
	}
	WARN_ON_ONCE(cp->dst[0].node != mte_to_node(
				mt_slot_locked(mas->tree, cp->slot, 0)));
	cp->dst[0].node->parent = ma_parent_ptr(mas_tree_parent(mas));
	mas->min = 0;
	mas->max = mt_max[cp->dst[0].mt];	/* the new root's own ceiling */
	mas->depth = 0;
	mas->node = mas_root_locked(mas);
	return true;
}

static inline bool cp_converged(struct maple_copy *cp, struct ma_state *mas,
				struct ma_state *sib)
{
	if (cp->d_count != 1 || sib->end)
		return false;

	cp->dst[0].node->parent = ma_parent_ptr(mas_mn(mas)->parent);
	return true;
}

/*
 * spanning_ascend() - See if a spanning store operation has to keep walking up
 * the tree
 * @cp: The maple_copy node
 * @l_wr_mas: The left maple write state
 * @r_wr_mas: The right maple write state
 * @sib: the maple state of the sibling
 *
 * Returns: True if another iteration is necessary.
 */
static bool spanning_ascend(struct maple_copy *cp, struct ma_state *mas,
			    struct ma_wr_state *l_wr_mas, struct ma_wr_state *r_wr_mas,
			    struct ma_state *sib)
{
	/* Stores past a 32-bit root widen 4G seam nodes on the way up. */
	bool promote = !mas->root_64b && mas->last > U32_MAX;
	u64 r_max;

	if (sib->end) {
		if (sib->max < l_wr_mas->mas->min)
			*l_wr_mas->mas = *sib;
		else
			*r_wr_mas->mas = *sib;
	}

	r_max = r_wr_mas->mas->max;
	if (promote && r_max == U32_MAX)
		r_max = U64_MAX;

	cp_dst_to_slots(cp, l_wr_mas->mas->min, r_max, mas);
	if (cp_is_new_root(cp, mas))
		return false;

	if ((cp->d_count == 1) &&
	    (mas_mn(l_wr_mas->mas) == mas_mn(r_wr_mas->mas)) &&
	    !(promote && cp->max == U64_MAX)) {
		cp->dst[0].node->parent = ma_parent_ptr(mas_mn(mas)->parent);
		return false;
	}

	cp->height++;
	wr_mas_ascend(l_wr_mas);
	wr_mas_ascend(r_wr_mas);
	return true;
}

static inline
void copy_tree_location(const struct ma_state *src, struct ma_state *dst)
{
	dst->node = src->node;
	dst->offset = src->offset;
	dst->min = src->min;
	dst->max = src->max;
	dst->end = src->end;
	dst->depth = src->depth;
}

/*
 * cp_ascend() - Ascend the tree and set up for the next split/rebalance loop
 * iteration, if necessary.
 * @cp: The maple copy node
 * @wr_mas: The maple write state
 * @sib: The maple state of the sibling
 * @parent: The parent maple state
 *
 * Return: True if another iteration on the next level is needed, false
 * otherwise.
 */
static inline bool cp_ascend(struct maple_copy *cp,
		struct ma_wr_state *wr_mas, struct ma_state *sib,
		struct ma_state *parent)
{
	struct ma_state *mas;
	u64 min, max;

	mas = wr_mas->mas;
	if (!sib->end) {
		min = mas->min;
		max = mas->max;
		wr_mas->offset_end = parent->offset;
	} else if (sib->min > mas->max) { /* Move right succeeded */
		min = mas->min;
		max = sib->max;
		wr_mas->offset_end = parent->offset + 1;
	} else {
		min = sib->min;
		max = mas->max;
		wr_mas->offset_end = parent->offset;
		parent->offset--;
	}

	cp_dst_to_slots(cp, min, max, mas);
	if (cp_is_new_root(cp, mas))
		return false;

	if (cp_converged(cp, mas, sib))
		return false;

	cp->height++;
	copy_tree_location(parent, mas);
	wr_mas_setup(wr_mas, mas);
	return true;
}

/*
 * mas_root_expand() - Expand a root to a node
 * @mas: The maple state
 * @entry: The entry to store into the tree
 */
static noinline void mas_root_expand(struct ma_state *mas, void *entry)
{
	void *contents = mas_root_locked(mas);
	u64 ceiling = (mas->last <= U32_MAX) ? U32_MAX : U64_MAX;
	enum maple_type type = maple_leaf_64;
	struct maple_node *node;
	void __rcu **slots;
	struct ma_layout l;
	int offset = 0;

	if (mt_has_marks(mas->tree))
		type = maple_mleaf_64;

	type = node_born_type(type, ceiling);
	mas->root_64b = !node_is_32b(type);
	node = mas_pop_node(mas);
	ma_layout_of(&l, node, type);
	l.min = 0;
	slots = ma_layout_slots(&l);
	node->parent = ma_parent_ptr(mas_tree_parent(mas));
	mas->node = mt_mk_node(node, type);
	mas->status = ma_active;

	if (mas->index) {
		if (contents) {
			rcu_assign_pointer(slots[offset], contents);
			ma_layout_set_pivot(&l, offset, 0);
			offset++;
		}
		if (!contents || mas->index > 1) {
			rcu_assign_pointer(slots[offset], NULL);
			ma_layout_set_pivot(&l, offset, mas->index - 1);
			offset++;
		}
	}

	rcu_assign_pointer(slots[offset], entry);
	ma_layout_set_pivot(&l, offset, mas->last);
	mas->offset = offset;
	if (mas->last != ceiling) {
		offset++;
		rcu_assign_pointer(slots[offset], NULL);
		ma_layout_set_pivot(&l, offset, ceiling);
	}

	if (l.t.mark)
		memset(ma_layout_marks(&l), 0, (offset + 1) * sizeof(u8));

	mas->end = offset;
	mas->seq = IS_ENABLED(CONFIG_PREEMPT_RT) ? MA_SEQ_NONE : 0;
	mas->max = ceiling;
	mt_set_height(mas->tree, 1);
	ma_leaf_clear_tail(&l, offset);
	if (ma_has_null(mas->tree, node, type, 0, ceiling))
		mas->node = mte_set_null(mas->node);
	/* swap the new root into the tree */
	rcu_assign_pointer(mas->tree->ma_root, mte_mk_root(mas->node));
}

/*
 * mas_store_root() - Storing value into root.
 * @mas: The maple state
 * @entry: The entry to store.
 *
 * There is no root node now and we are storing a value into the root - this
 * function either assigns the pointer or expands into a node.
 */
static inline void mas_store_root(struct ma_state *mas, void *entry)
{
	if (!entry) {
		if (!mas->index)
			rcu_assign_pointer(mas->tree->ma_root, NULL);
		mas->status = ma_none;
	} else if (mt_has_marks(mas->tree) || mas->last || mas->index) {
		mas_root_expand(mas, entry);
	} else if (((unsigned long) (entry) & 3) == 2) {
		mas_root_expand(mas, entry);
	} else {
		rcu_assign_pointer(mas->tree->ma_root, entry);
		mas->status = ma_root;
	}
}

/*
 * mas_is_span_wr() - Check if the write needs to be treated as a write that
 * spans the node.
 * @wr_mas: The maple write state
 *
 * Spanning writes are writes that start in one node and end in another.  A
 * %NULL that would sit beside a %NULL in a neighbouring node is made spanning
 * by mas_wr_extend_null() to keep gaps whole.  @type is the node's, which
 * the walk has as a constant.
 *
 * Return: True if this is a spanning write, false otherwise.
 */
static __always_inline bool mas_is_span_wr(struct ma_wr_state *wr_mas,
		enum maple_type type)
{
	u64 max = wr_mas->r_max;
	u64 last = wr_mas->mas->last;

	/* Contained in this pivot, fast path */
	if (last < max)
		return false;

	if (ma_is_leaf(type))
		max = wr_mas->mas->max;

	if (last <= max)
		return false;

	return true;
}

static inline void mas_wr_walk_descend(struct ma_wr_state *wr_mas)
{
	wr_mas->type = mas_node_type(wr_mas->mas, wr_mas->mas->node);
	mas_wr_node_walk(wr_mas);
	wr_mas->slots = ma_slots(wr_mas->node, wr_mas->type);
}

/* mas_wr_walk_descend() specialized for constant @type. */
static __always_inline
void ma_wr_walk_descend(struct ma_wr_state *wr_mas, enum maple_type type)
{
	wr_mas->type = type;
	if (ma_is_dense(type))
		mas_wr_dense_walk(wr_mas);
	else
		ma_wr_node_walk(wr_mas, type);
	wr_mas->slots = ma_slots(wr_mas->node, type);
}

/* One read of the state: each store into it would reload the pointer. */
static inline void mas_wr_walk_traverse(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;

	mas->max = wr_mas->r_max;
	mas->min = wr_mas->r_min;
	mas->node = wr_mas->content;
	mas->offset = 0;
	mas->depth++;
}

/*
 * ma_wr_walk_range() - Descend one internal level for a write.
 *
 * Return: false if the write spans this node, true on descent.
 */
static __always_inline bool ma_wr_walk_range(struct ma_wr_state *wr_mas,
		enum maple_type type)
{
	struct ma_state *mas = wr_mas->mas;

	ma_wr_walk_descend(wr_mas, type);
	if (unlikely(mas_is_span_wr(wr_mas, type)))
		return false;

	wr_mas->content = mas_slot_locked(mas, wr_mas->slots, mas->offset);
	if (mas->end < mt_slots[type] - 1)
		wr_mas->vacant_height = mas->depth + 1;

	if (ma_is_root(mas_mn(mas))) {
		/* root needs more than 2 entries to be sufficient + 1 */
		if (mas->end > 2)
			wr_mas->sufficient_height = 1;
	} else if (mas->end > mt_min_slots[type] + 1)
		wr_mas->sufficient_height = mas->depth + 1;

	mas_wr_walk_traverse(wr_mas);
	return true;
}

static __always_inline void mas_wr_walk_leaf_seq(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char end)
{
	struct maple_metadata *meta;

	if (mas->mas_flags & MA_STATE_PREALLOC)
		return;

	if (IS_ENABLED(CONFIG_PREEMPT_RT) || ma_is_dense(type) ||
	    end >= mt_pivots[type] - 1) {
		mas->seq = MA_SEQ_NONE;
		return;
	}

	meta = ma_meta(node, type);
	mas->seq = READ_ONCE(meta->collide) ? MA_SEQ_MAX :
		   READ_ONCE(meta->seq);
}

/* Leaf step for ma_wr_walk(): false if the write spans the leaf. */
static __always_inline bool ma_wr_walk_leaf(struct ma_wr_state *wr_mas,
		enum maple_type type)
{
	struct ma_state *mas = wr_mas->mas;

	ma_wr_walk_descend(wr_mas, type);
	mas_wr_walk_leaf_seq(mas, wr_mas->node, type, mas->end);
	if (unlikely(mas_is_span_wr(wr_mas, type)))
		return false;

	wr_mas->content = mas_slot_locked(mas, wr_mas->slots, mas->offset);
	return true;
}

/*
 * ma_wr_walk() - Walk the tree for a write under the write lock.
 *
 * Callers pass constant @bits so every level resolves a constant type.
 * Return: true if contained in one leaf, false on spanning write.
 */
static __always_inline bool ma_wr_walk(struct ma_wr_state *wr_mas,
		unsigned char bits)
{
	struct ma_state *mas = wr_mas->mas;

	while (true) {
		switch (mte_base_type(mas->node)) {
		case maple_range_64:
			if (!ma_wr_walk_range(wr_mas, maple_range_64 | bits))
				goto span;
			break;
		case maple_range_32:
			if (!ma_wr_walk_range(wr_mas, maple_range_32 | bits))
				goto span;
			break;
		case maple_leaf_64:
			if (!ma_wr_walk_leaf(wr_mas, maple_leaf_64 |
						     (bits & MAPLE_TYPE_MARKS)))
				goto span;
			return true;
		case maple_leaf_32:
			if (!ma_wr_walk_leaf(wr_mas, maple_leaf_32 |
						     (bits & MAPLE_TYPE_MARKS)))
				goto span;
			return true;
		case maple_dense:
		default:
			/* All valid base types are handled above. */
			if (!ma_wr_walk_leaf(wr_mas, maple_dense |
						     (bits & MAPLE_TYPE_MARKS)))
				goto span;
			return true;
		}
	}
span:
	trace_ma_write(TP_FCT, mas, wr_mas->r_max, wr_mas->entry);
	return false;
}

static noinline bool mas_wr_walk_marks(struct ma_wr_state *wr_mas)
{
	return ma_wr_walk(wr_mas, MAPLE_TYPE_MARKS);
}

static noinline bool mas_wr_walk_range(struct ma_wr_state *wr_mas)
{
	return ma_wr_walk(wr_mas, 0);
}

static noinline bool mas_wr_walk_dense(struct ma_wr_state *wr_mas)
{
	if (!ma_wr_walk_leaf(wr_mas, maple_dense)) {
		trace_ma_write(TP_FCT, wr_mas->mas, wr_mas->r_max,
			       wr_mas->entry);
		return false;
	}
	return true;
}

static __always_inline bool mas_wr_walk(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	struct maple_enode *enode;
	struct maple_node *node;
	void __rcu **slots;
	void *piv;
	enum maple_type type;
	unsigned char base, count, offset, depth;
	unsigned char vacant_h, suff_h;
	u64 min, max, index, last, r_min, r_max, rel;
	bool is_leaf, span = false;

	BUILD_BUG_ON(offsetof(struct maple_arange_32, pivot) !=
		     offsetof(struct maple_range_32, pivot));
	BUILD_BUG_ON(offsetof(struct maple_arange_64, pivot) !=
		     offsetof(struct maple_range_64, pivot));

	/* A tree holds gaps or marks, never both. */
	if (unlikely(mas->tree_type != MAPLE_TYPE_ALLOC)) {
		if (mas->tree_type == MAPLE_TYPE_MARKS)
			return mas_wr_walk_marks(wr_mas);
		return mas_wr_walk_range(wr_mas);
	}

	enode = mas->node;
	min = mas->min;
	max = mas->max;
	index = mas->index;
	last = mas->last;
	offset = mas->offset;
	depth = mas->depth;
	vacant_h = wr_mas->vacant_height;
	suff_h = wr_mas->sufficient_height;

	while (true) {
		node = mte_to_node(enode);
		base = mte_base_type(enode);
		if (unlikely(base == maple_dense)) {
			mas->node = enode;
			mas->min = min;
			mas->max = max;
			mas->offset = offset;
			mas->depth = depth;
			wr_mas->vacant_height = vacant_h;
			wr_mas->sufficient_height = suff_h;
			return mas_wr_walk_dense(wr_mas);
		}

		is_leaf = ma_is_leaf(base);
		rel = index - min;
		if (node_is_32b(base)) {
			u32 *pivots = node->mr32.pivot;

			if (is_leaf) {
				type = maple_leaf_32;
				count = ma_data_end32(node, maple_leaf_32,
						      pivots, max - min);
				mas_wr_walk_leaf_seq(mas, node, maple_leaf_32,
						     count);
				slots = node->mr32.slot;
			} else {
				type = maple_arange_32;
				count = node->ma32.meta.end;
				slots = node->ma32.slot;
			}

			while (offset < count && rel > pivots[offset])
				offset++;
			r_max = offset < count ? min + pivots[offset] : max;
			r_min = offset ? min + pivots[offset - 1] + 1 : min;
			piv = pivots;
		} else {
			u64 *pivots = node->mr64.pivot;

			if (is_leaf) {
				type = maple_leaf_64;
				count = ma_data_end64(node, maple_leaf_64,
						      pivots, max - min);
				mas_wr_walk_leaf_seq(mas, node, maple_leaf_64,
						     count);
				slots = node->mr64.slot;
			} else {
				type = maple_arange_64;
				count = node->ma64.meta.end;
				slots = node->ma64.slot;
			}

			while (offset < count && rel > pivots[offset])
				offset++;
			r_max = offset < count ? min + pivots[offset] : max;
			r_min = offset ? min + pivots[offset - 1] + 1 : min;
			piv = pivots;
		}

		if (unlikely(last > (is_leaf ? max : r_max))) {
			span = true;
			break;
		}

		if (is_leaf)
			break;

		if (count < mt_slots[type] - 1)
			vacant_h = depth + 1;
		if (ma_is_root(node)) {
			if (count > 2)
				suff_h = 1;
		} else if (count > mt_min_slots[type] + 1) {
			suff_h = depth + 1;
		}

		enode = mas_slot_locked(mas, slots, offset);
		min = r_min;
		max = r_max;
		offset = 0;
		depth++;
	}

	mas->node = enode;
	mas->min = min;
	mas->max = max;
	mas->offset = offset;
	mas->end = count;
	if (!is_leaf)
		mas->seq = MA_SEQ_NONE;
	mas->depth = depth;
	wr_mas->type = type;
	wr_mas->node = node;
	wr_mas->slots = slots;
	wr_mas->pivots = piv;
	wr_mas->r_min = r_min;
	wr_mas->r_max = r_max;
	wr_mas->offset_end = offset;
	wr_mas->vacant_height = vacant_h;
	wr_mas->sufficient_height = suff_h;
	if (unlikely(span)) {
		trace_ma_write(TP_FCT, mas, r_max, wr_mas->entry);
		return false;
	}
	wr_mas->content = mas_slot_locked(mas, slots, offset);
	return true;
}

static void mas_wr_walk_index(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;

	while (true) {
		mas_wr_walk_descend(wr_mas);
		wr_mas->content = mas_slot_locked(mas, wr_mas->slots,
						  mas->offset);
		if (ma_is_leaf(wr_mas->type))
			return;
		mas_wr_walk_traverse(wr_mas);
	}
}

/* Look up @index from root without disturbing @mas; out of line for stack. */
static noinline void *mas_wr_lookup(struct ma_state *mas, u64 index)
{
	MA_STATE(l, mas->tree, index, index);

	return mas_walk(&l);
}

/*
 * mas_next_is_null() - True if a NULL entry follows @mas->node.
 *
 * Checks an immediate sibling's parent NULL bit before walking from root.
 */
static bool mas_next_is_null(struct ma_state *mas)
{
	struct ma_parent p;

	if (likely(mas_load_parent(mas, mas->node, &p))) {
		bool has_sib;

		if (mas->tree_type == MAPLE_TYPE_ALLOC)
			has_sib = p.slot < ma_meta_end(p.node, p.type);
		else
			has_sib = p.slot + 1 < mt_pivots[p.type];

		if (has_sib) {
			struct maple_enode *sib;

			sib = mas_slot_locked(mas, ma_slots(p.node, p.type),
					      p.slot + 1);
			if (sib) {
				enum maple_type stype;

				if (!mte_has_null(sib))
					return false;

				stype = mas_node_type(mas, sib);
				if (mas_slot_locked(mas,
						    ma_slots(mte_to_node(sib),
							     stype), 0))
					return false;

				mas->last = mas->max + 1;
				return true;
			}
		}
	}

	if (mas_wr_lookup(mas, mas->max + 1))
		return false;

	mas->last = mas->max + 1;
	return true;
}

/* Does a NULL precede @mas->node?  The store then spans, as above. */
static bool mas_prev_is_null(struct ma_state *mas)
{
	struct ma_parent p;

	if (likely(mas_load_parent(mas, mas->node, &p)) && p.slot) {
		struct maple_enode *sib;
		struct maple_node *snode;
		enum maple_type stype;
		unsigned char send;
		u64 smin, smax;

		sib = mas_slot_locked(mas, ma_slots(p.node, p.type),
				      p.slot - 1);
		if (!mte_has_null(sib))
			return false;

		snode = mte_to_node(sib);
		stype = mas_node_type(mas, sib);
		smin = p.slot > 1 ?
		       ma_delta(p.node, p.type, p.slot - 2) + 1 : 0;
		smax = ma_delta(p.node, p.type, p.slot - 1);
		if (unlikely(ma_is_dense(stype)))
			send = smax - smin;
		else
			send = ma_data_end(snode, stype, smin, smax);
		if (mas_slot_locked(mas, ma_slots(snode, stype), send))
			return false;

		mas->index = mas->min - 1;
		return true;
	}

	if (mas_wr_lookup(mas, mas->min - 1))
		return false;

	mas->index = mas->min - 1;
	return true;
}

/*
 * mas_extend_spanning_null() - Extend a store of a %NULL to include surrounding %NULLs.
 * @l_wr_mas: The left maple write state
 * @r_wr_mas: The right maple write state
 */
static inline void mas_extend_spanning_null(struct ma_wr_state *l_wr_mas,
					    struct ma_wr_state *r_wr_mas)
{
	struct ma_state *r_mas = r_wr_mas->mas;
	struct ma_state *l_mas = l_wr_mas->mas;
	unsigned char l_slot;

	l_slot = l_mas->offset;
	if (!l_wr_mas->content)
		l_mas->index = l_wr_mas->r_min;

	if ((l_mas->index == l_wr_mas->r_min) &&
		 (l_slot &&
		  !mas_slot_locked(l_mas, l_wr_mas->slots, l_slot - 1))) {
		if (unlikely(ma_is_dense(l_wr_mas->type))) {
			/* Rewind to first slot of preceding NULL run. */
			l_slot--;
			while (l_slot &&
			       !mas_slot_locked(l_mas, l_wr_mas->slots, l_slot - 1))
				l_slot--;

			l_mas->index = l_mas->min + l_slot;
			l_mas->offset = l_slot;
		} else {
			if (l_slot > 1)
				l_mas->index = wr_piv(l_wr_mas, l_slot - 2) + 1;
			else
				l_mas->index = l_mas->min;

			l_mas->offset = l_slot - 1;
		}

		l_wr_mas->r_min = l_mas->index;
	}

	if (!r_wr_mas->content) {
		if (r_mas->last < r_wr_mas->r_max)
			r_mas->last = r_wr_mas->r_max;
		r_mas->offset++;
	}
}

static inline void *mas_started_walk(struct ma_state *mas, void *entry)
{
	if (mas_is_none(mas))
		return NULL;

	if (mas_is_ptr(mas))
		return entry;

	if (unlikely(mas_above_ceiling(mas, mas->index))) {
		/* The none state is the gap from the ceiling up. */
		mas->min = mas_tree_max(mas) + 1;
		mas->node = NULL;
		mas->status = ma_none;
		mas->offset = MAPLE_NODE_SLOTS;
		return NULL;
	}

	return mtree_range_walk(mas);
}

static inline void *mas_state_walk(struct ma_state *mas)
{
	void *entry;

	entry = mas_start(mas);
	return mas_started_walk(mas, entry);
}

static inline void *mas_state_wr_walk(struct ma_state *mas)
{
	void *entry;

	entry = mas_start_wr(mas);
	return mas_started_walk(mas, entry);
}

struct ma_lookup {
	u64 min;
	void *entry;
};

/*
 * ma_lookup_node() - Descend one non-dense node for @index, returning the
 * child slot and its range minimum.
 *
 * Rebalance can leave a 64-bit node under a 32-bit parent, so width comes from
 * @type rather than the parent.
 */
static __always_inline
struct ma_lookup ma_lookup_node(struct maple_tree *mt, struct maple_node *node,
		enum maple_type type, u64 index, u64 min)
{
	struct ma_lookup l;
	unsigned int count = mt_pivots[type];
	unsigned int offset, i;
	u64 rel = index - min;

	if (node_is_32b(type)) {
		u32 *pivots = ma_pivots32(node, type);

		offset = ma_scan32(pivots, count, rel);
		i = offset - (offset != 0);
		l.min = offset ? min + pivots[i] + 1 : min;
	} else {
		u64 *pivots = ma_pivots(node, type);

		offset = ma_scan64(pivots, count, rel);
		i = offset - (offset != 0);
		l.min = offset ? min + pivots[i] + 1 : min;
	}

	l.entry = mt_slot(mt, ma_slots(node, type), offset);
	return l;
}

static noinline unsigned int ma_lookup_scan_from(struct maple_node *node,
		enum maple_type type, unsigned int offset, unsigned int limit,
		u64 rel)
{
	if (node_is_32b(type)) {
		const u32 *pivots = ma_pivots32(node, type);

		while (offset < limit && rel > READ_ONCE(pivots[offset]))
			offset++;
	} else {
		const u64 *pivots = ma_pivots(node, type);

		while (offset < limit && rel > READ_ONCE(pivots[offset]))
			offset++;
	}
	return offset;
}

#ifdef CONFIG_64BIT
static inline bool ma_lookup_leaf_mod_ok(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 rel,
		u16 prev_seq, void **entry_out, unsigned int *start_out)
{
	struct maple_metadata *meta = ma_meta(node, type);
	u16 base = prev_seq & ~1U;
	union ma_seq_mod sm1 = ma_seq_read_mod(meta);
	union ma_seq_mod sm2;
	unsigned int offset;
	void *entry;

	*start_out = 0;
	if (!sm1.mod_start || (u16)(sm1.seq - base - 1) > 1)
		return false;

	smp_rmb();
	offset = ma_lookup_scan_from(node, type, 0, sm1.mod_start, rel);
	if (offset >= sm1.mod_start) {
		*start_out = sm1.mod_start;
		return false;
	}

	entry = mt_slot(mt, ma_slots(node, type), offset);
	smp_rmb();
	sm2 = ma_seq_read_mod(meta);
	if (unlikely(ma_dead_node(node)))
		return false;

	if (sm2.seq != sm1.seq &&
	    !((sm1.seq & 1) && sm2.seq == (u16)(sm1.seq + 1)))
		return false;

	*entry_out = entry;
	return true;
}
#else
static inline bool ma_lookup_leaf_mod_ok(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 rel,
		u16 prev_seq, void **entry_out, unsigned int *start_out)
{
	*start_out = 0;
	return false;
}
#endif

static noinline void *ma_lookup_leaf_spin(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 rel,
		u16 expect_seq, unsigned int start)
{
	unsigned int count = mt_pivots[type];

	ma_seq_collide(node, type);
	for (;;) {
		u16 seq = READ_ONCE(ma_meta(node, type)->seq);
		unsigned int offset;
		void *entry;

		if (unlikely(seq & 1)) {
			if (unlikely(ma_dead_node(node)))
				return XA_RETRY_ENTRY;
			cpu_relax();
			continue;
		}
		smp_rmb();
		offset = ma_lookup_scan_from(node, type,
					     seq == expect_seq ? start : 0,
					     count, rel);
		entry = mt_slot(mt, ma_slots(node, type), offset);
		smp_rmb();
		if (likely(READ_ONCE(ma_meta(node, type)->seq) == seq))
			return entry;
		if (unlikely(ma_dead_node(node)))
			return XA_RETRY_ENTRY;
	}
}

static noinline void *ma_lookup_leaf_retry(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 rel,
		u16 prev_seq)
{
	unsigned int start = 0;
	void *entry;

	if (ma_lookup_leaf_mod_ok(mt, node, type, rel, prev_seq, &entry,
				  &start))
		return entry;

	return ma_lookup_leaf_spin(mt, node, type, rel, (prev_seq & ~1U) + 2,
				   start);
}

static noinline void *ma_lookup_leaf_full(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 rel)
{
	unsigned int offset = ma_scan_node(node, type, mt_pivots[type], rel);

	return mt_slot(mt, ma_slots(node, type), offset);
}

static __always_inline void *ma_lookup_leaf(struct maple_tree *mt,
		struct maple_node *node, enum maple_type type, u64 index,
		u64 min)
{
	unsigned int count = mt_pivots[type];
	u64 rel = index - min;
	unsigned int offset;
	void *entry;
	u16 seq;

	if (unlikely(!ma_leaf_has_seq(node, type)))
		return ma_lookup_leaf_full(mt, node, type, rel);

	seq = READ_ONCE(ma_meta(node, type)->seq);
	if (unlikely(seq & 1))
		return ma_lookup_leaf_retry(mt, node, type, rel, seq);
	smp_rmb();

	offset = ma_scan_node(node, type, count - 1, rel);
	entry = mt_slot(mt, ma_slots(node, type), offset);
	smp_rmb();
	if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
		return ma_lookup_leaf_retry(mt, node, type, rel, seq);
	return entry;
}

/*
 * ma_lookup_walk() - Quick RCU lookup walking directly from @root in registers.
 * @mt: The maple tree
 * @root: The safe decoded root enode
 * @index: The index to look up
 * @bits: The tree type bits, a constant at the call
 *
 * Return: The entry for @index, or XA_RETRY_ENTRY on dead node.
 */
static __always_inline void *ma_lookup_walk(struct maple_tree *mt,
		struct maple_enode *root, u64 index, unsigned char bits)
{
	struct ma_lookup l = { .min = 0, .entry = root };
	struct maple_node *node;
	unsigned char base;

	node = mte_to_node(l.entry);
	base = mte_base_type(l.entry);
	while (!ma_is_leaf(base)) {
		if (base == maple_range_32)
			l = ma_lookup_node(mt, node, maple_range_32 | bits,
					   index, l.min);
		else
			l = ma_lookup_node(mt, node, maple_range_64 | bits,
					   index, l.min);
		if (unlikely(ma_dead_node(node)))
			return XA_RETRY_ENTRY;

		node = mte_to_node(l.entry);
		base = mte_base_type(l.entry);
	}

	bits &= MAPLE_TYPE_MARKS;
	if (unlikely(base == maple_dense)) {
		enum maple_type type = maple_dense | bits;

		WARN_ON_ONCE(index - l.min >= mt_slots[type]);
		l.entry = mt_slot(mt, ma_slots(node, type), index - l.min);
	} else if (base == maple_leaf_32) {
		l.entry = ma_lookup_leaf(mt, node, maple_leaf_32 | bits,
					 index, l.min);
	} else {
		l.entry = ma_lookup_leaf(mt, node, maple_leaf_64 | bits,
					 index, l.min);
	}

	if (unlikely(ma_dead_node(node)))
		return XA_RETRY_ENTRY;

	return l.entry;
}

static noinline void *mt_lookup_walk_marks(struct maple_tree *mt,
		struct maple_enode *root, u64 index)
{
	return ma_lookup_walk(mt, root, index, MAPLE_TYPE_MARKS);
}

static noinline void *mt_lookup_walk(struct maple_tree *mt,
		struct maple_enode *root, u64 index)
{
	return ma_lookup_walk(mt, root, index, 0);
}

static inline bool mas_is_whole_tree(const struct ma_state *mas)
{
	return !mas->index && mas->last >= mas_tree_max(mas);
}

static void mte_destroy_walk(struct maple_enode *, struct maple_tree *);
/*
 * mas_new_root() - Create a new root node that only contains the entry passed
 * in.
 * @mas: The maple state
 * @entry: The entry to store.
 *
 * Only valid when the index == 0 and the last == U64_MAX
 */
static inline void mas_new_root(struct ma_state *mas, void *entry)
{
	struct maple_enode *root = mas_root_locked(mas);
	enum maple_type type = maple_leaf_64;
	u64 ceiling = (mas->last <= U32_MAX) ? U32_MAX : U64_MAX;
	struct maple_node *node;
	void __rcu **slots;
	struct ma_layout l;
	unsigned char offset = 0;

	/* Store starts at 0 and reaches at least the current ceiling. */
	WARN_ON_ONCE(!mas_is_whole_tree(mas));

	if (!entry) {
		mt_set_height(mas->tree, 0);
		rcu_assign_pointer(mas->tree->ma_root, entry);
		mas->status = ma_start;
		goto done;
	}

	if (mt_has_marks(mas->tree))
		type = maple_mleaf_64;

	type = node_born_type(type, ceiling);
	mas->root_64b = !node_is_32b(type);
	node = mas_pop_node(mas);
	ma_layout_of(&l, node, type);
	l.min = 0;
	slots = ma_layout_slots(&l);
	node->parent = ma_parent_ptr(mas_tree_parent(mas));
	mas->node = mt_mk_node(node, type);
	mas->status = ma_active;
	rcu_assign_pointer(slots[0], entry);
	ma_layout_set_pivot(&l, 0, mas->last);
	/* A store short of the ceiling leaves a trailing NULL up to it. */
	if (mas->last != ceiling) {
		offset++;
		rcu_assign_pointer(slots[offset], NULL);
		ma_layout_set_pivot(&l, offset, ceiling);
		mas->node = mte_set_null(mas->node);
	}
	mas->min = 0;
	mas->offset = 0;
	mas->end = offset;
	mas->seq = IS_ENABLED(CONFIG_PREEMPT_RT) ? MA_SEQ_NONE : 0;
	mas->max = ceiling;
	if (l.t.mark) {
		u8 *marks = ma_layout_marks(&l);

		marks[0] = xa_is_node(root) ?
			   ma_marks_for_parent(mte_to_node(root),
					       mas_node_type(mas, root)) : 0;
		if (offset)
			marks[offset] = 0;
	}
	ma_leaf_clear_tail(&l, offset);
	mt_set_height(mas->tree, 1);
	rcu_assign_pointer(mas->tree->ma_root, mte_mk_root(mas->node));

done:
	if (xa_is_node(root))
		mte_destroy_walk(root, mas->tree);
}
/*
 * mas_wr_spanning_store() - Create a subtree with the store operation completed
 * and new nodes where necessary, then place the sub-tree in the actual tree.
 * Note that mas is expected to point to the node which caused the store to
 * span.
 * @wr_mas: The maple write state
 */
static void mas_wr_spanning_store(struct ma_wr_state *wr_mas)
{
	struct maple_copy cp;
	struct ma_state *mas;
	struct ma_state sib;

	/* Left and Right side of spanning store */
	MA_STATE(r_mas, NULL, 0, 0);
	MA_WR_STATE(r_wr_mas, &r_mas, wr_mas->entry);

	/*
	 * A store operation that spans multiple nodes is called a spanning
	 * store and is handled early in the store call stack by the function
	 * mas_is_span_wr().  When a spanning store is identified, the maple
	 * state is duplicated.  The first maple state walks the left tree path
	 * to ``index``, the duplicate walks the right tree path to ``last``.
	 * The data in the two nodes are combined into a single node, two nodes,
	 * or possibly three nodes (see the 3-way split above).  A ``NULL`` is
	 * extended over any ``NULL`` it would sit beside, in this node or the
	 * neighbours, so gaps stay whole.
	 */
	mas = wr_mas->mas;
	trace_ma_op(TP_FCT, mas);

	/* Whole-tree store from 0; last > U32_MAX promotes to 64-bit. */
	if (unlikely(mas_is_whole_tree(mas)))
		return mas_new_root(mas, wr_mas->entry);
	/*
	 * Node rebalancing may occur due to this store, so there may be three new
	 * entries per level plus a new root.
	 */

	/*
	 * Set up right side.  Need to get to the next offset after the spanning
	 * store to ensure it's not NULL and to combine both the next node and
	 * the node with the start together.
	 */
	r_mas = *mas;
	/* Avoid overflow, walk to next slot in the tree. */
	if (r_mas.last < mas_tree_max(mas))
		r_mas.last++;

	r_mas.index = r_mas.last;
	mas_wr_walk_index(&r_wr_mas);
	r_mas.last = r_mas.index = mas->last;
	r_wr_mas.end_piv = r_wr_mas.r_max;

	/* Set up left side. */
	mas_wr_walk_index(wr_mas);

	if (!wr_mas->entry) {
		mas_extend_spanning_null(wr_mas, &r_wr_mas);
		mas->last = r_mas.last;
	}

	/* expanding NULLs may make this cover the entire range */
	if (!mas->index && r_mas.last >= mas_tree_max(mas)) {
		mas_set_range(mas, 0, r_mas.last);
		return mas_new_root(mas, wr_mas->entry);
	}

	cp_leaf_init(&cp, mas, wr_mas, &r_wr_mas);
	do {
		spanning_data(&cp, wr_mas, &r_wr_mas, &sib);
		multi_src_setup(&cp, wr_mas, &r_wr_mas, &sib);
		dst_setup(&cp, mas, wr_mas->type, cp_data_min(mas, &sib),
			  !wr_mas->entry,
			  sib.end != 0 || mas_mn(wr_mas->mas) != mas_mn(&r_mas));
		cp_data_write(&cp, mas, cp_data_min(mas, &sib));
	} while (spanning_ascend(&cp, mas, wr_mas, &r_wr_mas, &sib));

	mas_wmb_replace(mas, &cp);
}

static inline u8 mas_wr_node_replace(struct ma_wr_state *wr_mas,
		unsigned char offset_end, unsigned char new_end)
{
	struct ma_state *mas = wr_mas->mas;
	struct maple_enode *old_enode = mas->node;
	enum maple_type type = wr_mas->type;
	unsigned char old_offset = mas->offset;
	unsigned char entry_offset, suffix_len, node_pivots, i;
	struct maple_node *newnode;
	void __rcu **dst_slots;
	u8 *src_marks, *dst_marks;
	struct ma_layout l;
	u8 entry_marks;

	entry_marks = 0;
	entry_offset = old_offset + (wr_mas->r_min < mas->index);
	newnode = mas_pop_node(mas);
	newnode->parent = mas_mn(mas)->parent;
	ma_layout_of(&l, newnode, type);
	l.min = mas->min;
	node_pivots = l.t.pivots;
	dst_slots = ma_layout_slots(&l);
	dst_marks = src_marks = NULL;
	if (l.t.mark) {
		dst_marks = ma_layout_marks(&l);
		src_marks = (void *)wr_mas->node + l.t.mark;
	}
	if (old_offset) {
		if (l.t.is32) {
			u32 *dp = ma_layout_p32(&l);
			const u32 *sp = wr_mas->pivots32;

			for (i = 0; i < old_offset; i++) {
				dp[i] = sp[i];
				dst_slots[i] = wr_mas->slots[i];
			}
		} else {
			u64 *dp = ma_layout_p64(&l);
			const u64 *sp = wr_mas->pivots;

			for (i = 0; i < old_offset; i++) {
				dp[i] = sp[i];
				dst_slots[i] = wr_mas->slots[i];
			}
		}
		if (dst_marks)
			memcpy(dst_marks, src_marks, old_offset);
	}

	if (entry_offset != old_offset) {
		rcu_assign_pointer(dst_slots[old_offset], wr_mas->content);
		ma_layout_set_pivot(&l, old_offset, mas->index - 1);
		if (dst_marks)
			dst_marks[old_offset] = src_marks[old_offset];
	}

	if (entry_offset < node_pivots)
		ma_layout_set_pivot(&l, entry_offset, mas->last);
	rcu_assign_pointer(dst_slots[entry_offset], wr_mas->entry);

	if (offset_end <= mas->end) {
		void __rcu **ds = dst_slots + entry_offset + 1;
		void __rcu **ss = wr_mas->slots + offset_end;

		suffix_len = mas->end - offset_end + 1;
		if (suffix_len > 1) {
			if (l.t.is32) {
				u32 *dp = ma_layout_p32(&l) + entry_offset + 1;
				const u32 *sp = wr_mas->pivots32 + offset_end;

				for (i = 0; i < suffix_len - 1; i++) {
					dp[i] = sp[i];
					ds[i] = ss[i];
				}
			} else {
				u64 *dp = ma_layout_p64(&l) + entry_offset + 1;
				const u64 *sp = wr_mas->pivots + offset_end;

				for (i = 0; i < suffix_len - 1; i++) {
					dp[i] = sp[i];
					ds[i] = ss[i];
				}
			}
		}
		dst_slots[new_end] = wr_mas->slots[mas->end];
		if (dst_marks)
			memcpy(dst_marks + entry_offset + 1,
			       src_marks + offset_end, suffix_len);
		if (new_end < node_pivots)
			ma_layout_set_pivot(&l, new_end, mas->max);
	}

	if (dst_marks) {
		entry_marks = ma_marks_union(src_marks, old_offset,
					     wr_mas->offset_end);
		dst_marks[entry_offset] = wr_mas->entry ? entry_marks : 0;
	}

	mas->offset = entry_offset;
	ma_leaf_clear_tail(&l, new_end);
	mas->seq = ma_leaf_has_seq(newnode, type) ? 0 : MA_SEQ_NONE;
	mas->node = mt_mk_node(newnode, type);
	mas_replace_node(mas, old_enode, mas_mt_height(mas));
	return wr_mas->entry ? 0 : entry_marks;
}

static __always_inline bool
ma_wr_can_inplace_rcu_type(const struct ma_state *mas, enum maple_type type,
			   unsigned char new_end)
{
	unsigned char lim = mt_pivots[type] - 1;

	if (IS_ENABLED(CONFIG_PREEMPT_RT))
		return false;

	return mas->end < lim && new_end < lim && mas->seq < MA_SEQ_MAX;
}

static __always_inline bool
ma_wr_can_inplace_rcu(struct ma_wr_state *wr_mas, unsigned char new_end)
{
	return ma_wr_can_inplace_rcu_type(wr_mas->mas, wr_mas->type, new_end);
}

static noinline void ma_wr_shift_rcu(struct ma_wr_state *wr_mas,
		unsigned char offset_end, unsigned char suffix_len, int delta,
		u8 *marks)
{
	void __rcu **slots = wr_mas->slots;
	int step = delta > 0 ? -1 : 1;
	int start = delta > 0 ? suffix_len - 1 : 0;
	int k, i;

	for (k = 0, i = start; k < suffix_len; k++, i += step)
		RCU_INIT_POINTER(slots[offset_end + delta + i],
				 rcu_dereference_protected(slots[offset_end + i], 1));
	if (suffix_len > 1) {
		int pstart = delta > 0 ? suffix_len - 2 : 0;

		if (node_is_32b(wr_mas->type)) {
			for (k = 0, i = pstart; k < suffix_len - 1; k++, i += step)
				WRITE_ONCE(wr_mas->pivots32[offset_end + delta + i],
					   wr_mas->pivots32[offset_end + i]);
		} else {
			for (k = 0, i = pstart; k < suffix_len - 1; k++, i += step)
				WRITE_ONCE(wr_mas->pivots[offset_end + delta + i],
					   wr_mas->pivots[offset_end + i]);
		}
	}
	if (marks) {
		for (k = 0, i = start; k < suffix_len; k++, i += step)
			WRITE_ONCE(marks[offset_end + delta + i],
				   marks[offset_end + i]);
	}
}

static noinline u8 mas_wr_node_shift(struct ma_wr_state *wr_mas,
		unsigned char offset_end, unsigned char new_end)
{
	struct ma_state *mas = wr_mas->mas;
	struct maple_node *node = wr_mas->node;
	enum maple_type type = wr_mas->type;
	void __rcu **slots = wr_mas->slots;
	unsigned char old_offset = mas->offset;
	unsigned char entry_offset, suffix_len, node_pivots;
	bool in_rcu = mt_in_rcu(mas->tree);
	u8 entry_marks;
	u8 *marks;
	struct ma_seq_guard g = { };
	int delta;

	entry_marks = 0;
	suffix_len = 0;
	node_pivots = mt_pivots[type];
	entry_offset = old_offset + (wr_mas->r_min < mas->index);
	marks = ma_marks(node, type);
	if (marks)
		entry_marks = ma_marks_union(marks, old_offset, wr_mas->offset_end);

	delta = entry_offset + 1 - offset_end;
	if (offset_end <= mas->end)
		suffix_len = mas->end - offset_end + 1;

	if (in_rcu)
		g = ma_seq_write_begin(ma_meta(node, type), old_offset);

	if (suffix_len && delta) {
		if (in_rcu) {
			ma_wr_shift_rcu(wr_mas, offset_end, suffix_len, delta,
					marks);
		} else {
			memmove(slots + offset_end + delta, slots + offset_end,
				sizeof(void __rcu *) * suffix_len);
			if (suffix_len > 1) {
				if (node_is_32b(type))
					memmove(wr_mas->pivots32 + offset_end + delta,
						wr_mas->pivots32 + offset_end,
						sizeof(u32) * (suffix_len - 1));
				else
					memmove(wr_mas->pivots + offset_end + delta,
						wr_mas->pivots + offset_end,
						sizeof(u64) * (suffix_len - 1));
			}
			if (marks)
				memmove(marks + offset_end + delta,
					marks + offset_end, suffix_len);
		}
	}

	if (entry_offset != old_offset)
		wr_set_piv(wr_mas, old_offset, mas->index - 1);

	if (entry_offset < node_pivots)
		wr_set_piv(wr_mas, entry_offset, mas->last);
	rcu_assign_pointer(slots[entry_offset], wr_mas->entry);
	if (suffix_len && new_end < node_pivots)
		wr_set_piv(wr_mas, new_end, mas->max);
	if (marks)
		WRITE_ONCE(marks[entry_offset], wr_mas->entry ? entry_marks : 0);

	mas->offset = entry_offset;
	if (new_end < mas->end) {
		if (in_rcu)
			node_clear_range_rcu(node, type, new_end + 1, mas->end);
		else
			node_clear_range(node, type, new_end + 1, mas->end);
	}
	if (in_rcu) {
		WRITE_ONCE(g.meta->end, new_end);
		ma_seq_write_end(mas, g);
	} else {
		mas_leaf_set_meta(node, type, new_end);
		mas_leaf_set_seq(mas, node, type);
	}
	return wr_mas->entry ? 0 : entry_marks;
}

/*
 * mas_wr_node_store() - Attempt to store the value in a node
 * @wr_mas: The maple write state
 *
 * Attempts to reuse the node, but may allocate.
 */
static noinline void mas_wr_node_store(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char offset_end = wr_mas->offset_end;
	unsigned char new_end, i;
	bool gap;
	u8 lost;

	trace_ma_op(TP_FCT, mas);
	gap = !wr_mas->entry;
	for (i = mas->offset; !gap && i <= offset_end; i++)
		gap = !wr_mas->slots[i];

	new_end = mas->end + 1 - offset_end + mas->offset;
	if (mas->last == wr_mas->end_piv) {
		offset_end++;
		new_end--;
	}

	if (wr_mas->r_min < mas->index)
		new_end++;

	if (mt_in_rcu(mas->tree) && !ma_wr_can_inplace_rcu(wr_mas, new_end))
		lost = mas_wr_node_replace(wr_mas, offset_end, new_end);
	else
		lost = mas_wr_node_shift(wr_mas, offset_end, new_end);

	trace_ma_write(TP_FCT, mas, 0, wr_mas->entry);
	if (gap)
		mas_wr_update_parents(wr_mas, lost);
	mas->end = new_end;
}

static __always_inline void ma_slot_write_pivots(struct ma_wr_state *wr_mas,
		unsigned char offset, u64 d0, bool expand, u64 d1)
{
	if (node_is_32b(wr_mas->type)) {
		WRITE_ONCE(wr_mas->pivots32[offset], (u32)d0);
		if (expand)
			WRITE_ONCE(wr_mas->pivots32[offset + 1], (u32)d1);
	} else {
		WRITE_ONCE(wr_mas->pivots[offset], d0);
		if (expand)
			WRITE_ONCE(wr_mas->pivots[offset + 1], d1);
	}
}

/*
 * mas_wr_slot_store: Attempt to store a value in a slot.
 * @wr_mas: the maple write state
 */
static inline void mas_wr_slot_store(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char offset = mas->offset;
	void __rcu **slots = wr_mas->slots;
	unsigned char dst = offset;
	u8 *marks = NULL;
	u8 entry_marks = 0;
	u8 lost = 0;
	bool gap = false;
	bool in_rcu = mt_in_rcu(mas->tree);
	bool expand = wr_mas->offset_end - offset != 1;
	struct ma_seq_guard g = { };
	u64 piv0, d0, d1 = 0;

	MAS_WR_BUG_ON(wr_mas, in_rcu && !ma_wr_can_inplace_rcu(wr_mas, mas->end));

	/* The new entry gets the union of the marks of the ranges it covers */
	if (mt_has_marks(mas->tree)) {
		marks = ma_marks(wr_mas->node, wr_mas->type);
		entry_marks = ma_marks_union(marks, offset, wr_mas->offset_end);
	}

	gap |= !wr_mas->content;
	gap |= !mt_slot_locked(mas->tree, slots, offset + 1);
	if (unlikely(expand))
		gap |= !mt_slot_locked(mas->tree, slots, offset + 2);

	if (mas->index > wr_mas->r_min)
		dst++;
	piv0 = (!expand && dst == offset) ? mas->last : mas->index - 1;
	ma_warn_pivot(wr_mas->type, mas->min, piv0);
	d0 = piv0 - mas->min;
	if (unlikely(expand)) {
		ma_warn_pivot(wr_mas->type, mas->min, mas->last);
		d1 = mas->last - mas->min;
	}

	if (in_rcu)
		g = ma_seq_write_begin(ma_meta(wr_mas->node, wr_mas->type),
				       offset);

	rcu_assign_pointer(slots[dst], wr_mas->entry);
	ma_slot_write_pivots(wr_mas, offset, d0, expand, d1);

	mas->offset = dst;
	if (marks) {
		if (wr_mas->entry) {
			WRITE_ONCE(marks[dst], entry_marks);
		} else {
			WRITE_ONCE(marks[dst], 0);
			lost = entry_marks;
		}
	}

	if (in_rcu)
		ma_seq_write_end(mas, g);

	trace_ma_write(TP_FCT, mas, 0, wr_mas->entry);
	/*
	 * Only update the parents when the new entry is empty or there is an
	 * empty entry in the original two ranges.
	 */
	if (unlikely(!wr_mas->entry || gap))
		mas_wr_update_parents(wr_mas, lost);
}

/*
 * mas_wr_span_walk() - Walk left and right bounds of a spanning store.
 *
 * Return: true if any level mixes a 32-bit side across a > 4G span (which may
 * require 3 nodes even without full sides).
 */
static bool mas_wr_span_walk(struct ma_wr_state *l_wr, struct ma_wr_state *r_wr,
		unsigned char *l_slot, unsigned char *r_slot)
{
	struct ma_state *l_mas = l_wr->mas;
	struct ma_state *r_mas = r_wr->mas;
	bool mixed = false;
	bool first = true;

	while (true) {
		mas_wr_walk_descend(l_wr);
		mas_wr_walk_descend(r_wr);
		if (first) {
			*l_slot = l_mas->offset;
			*r_slot = r_mas->offset;
			first = false;
		}
		if ((node_is_32b(l_wr->type) || node_is_32b(r_wr->type)) &&
		    r_mas->max - l_mas->min > U32_MAX)
			mixed = true;

		l_wr->content = mas_slot_locked(l_mas, l_wr->slots, l_mas->offset);
		r_wr->content = mas_slot_locked(r_mas, r_wr->slots, r_mas->offset);
		if (ma_is_leaf(l_wr->type))
			return mixed;

		mas_wr_walk_traverse(l_wr);
		mas_wr_walk_traverse(r_wr);
	}
}

/* Convert a single-parent adjacent-leaf span to rebalance when safe. */
static inline bool mas_wr_span_rebalance(struct ma_wr_state *wr_mas,
		struct ma_wr_state *l_wr, struct ma_wr_state *r_wr,
		unsigned char l_slot, unsigned char r_slot, bool mixed)
{
	struct ma_state *mas = wr_mas->mas;
	struct ma_state *l_mas = l_wr->mas;
	struct ma_state *r_mas = r_wr->mas;
	enum maple_type mt, mt32, p_type;
	unsigned char l_left, r_right, data, cap, cap32;
	bool l_dense, r_dense, l_split, r_split;

	if (l_mas->depth != mas->depth + 1 || r_slot != l_slot + 1 ||
	    mas->last > mas->max || mas->last < r_mas->min ||
	    mas_is_whole_tree(mas) || mixed)
		return false;

	l_dense = ma_is_dense(l_wr->type);
	r_dense = ma_is_dense(r_wr->type);
	mt = node_born_type(mt_leaf_type(mas->tree), r_mas->max - l_mas->min);
	l_left = l_mas->offset;
	if (unlikely(l_dense) && l_left)
		l_left = ma_dense_count(mas->tree, l_wr->slots, 0, l_left - 1);
	l_split = (l_wr->r_min < mas->index) && (wr_mas->entry || l_wr->content);
	if (!wr_mas->entry && l_wr->content && !l_split && l_mas->offset &&
	    !mas_slot_locked(l_mas, l_wr->slots, l_mas->offset - 1))
		l_left--;
	r_split = (r_wr->r_max > mas->last) && (wr_mas->entry || r_wr->content);
	if (unlikely(r_dense))
		r_right = r_wr->offset_end < r_mas->end ?
			  ma_dense_count(mas->tree, r_wr->slots,
					 r_wr->offset_end + 1, r_mas->end) : 0;
	else
		r_right = r_mas->end - r_wr->offset_end;
	data = l_left + l_split + 1 + r_split + r_right;
	cap = mt_slots[mt];
	if (data <= mt_min_slots[mt])
		return false;

	if (data > 2 * cap) {
		if (wr_mas->entry || l_dense == r_dense)
			return false;
		mt32 = node_born_type(mt, 0);
		cap32 = mt_slots[mt32];
		if (data < cap32 + mt_min_slots[mt] + 3)
			return false;
		if (l_dense && (l_left <= cap32 || data - l_left > cap))
			return false;
		if (r_dense && (r_right <= cap32 || data - r_right > cap))
			return false;
	}

	p_type = mas_node_type(mas, mas->node);
	wr_mas->vacant_height = mas->depth + 1;
	if ((data > cap &&
	     r_mas->max - l_mas->min >= mt_slots[mt_dense_type(mas->tree)]) ||
	    mte_is_root(mas->node) || mas->end > mt_min_slots[p_type])
		wr_mas->sufficient_height = mas->depth + 1;

	l_mas->last = mas->last;
	*mas = *l_mas;
	wr_mas->node = l_wr->node;
	wr_mas->type = l_wr->type;
	wr_mas->pivots = l_wr->pivots;
	wr_mas->slots = l_wr->slots;
	wr_mas->r_min = l_wr->r_min;
	wr_mas->r_max = l_wr->r_max;
	wr_mas->content = l_wr->content;
	wr_mas->offset_end = l_wr->offset_end;
	wr_mas->end_piv = l_wr->r_max;
	return true;
}

/*
 * mas_wr_span_rewalk() - Adjust spanning bounds for adjacent NULLs, compute
 * per-level node counts, and convert safe 2-leaf spans to wr_rebalance.
 */
static noinline void mas_wr_span_rewalk(struct ma_wr_state *wr_mas)
{
	mas_wr_reset(wr_mas);
	mas_wr_walk(wr_mas);
}

static noinline enum store_type mas_wr_span_setup(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	struct ma_state l_mas, r_mas;
	MA_WR_STATE(l_wr, &l_mas, wr_mas->entry);
	MA_WR_STATE(r_wr, &r_mas, wr_mas->entry);
	unsigned char l_slot, r_slot;
	u64 last = mas->last;
	bool mixed;

	if (mas->last < mas_tree_max(mas))
		mas->last++;

	if (!mte_is_leaf(mas->node) && mas->last <= mas->max)
		goto span_walk;

walk:
	/* Walk to the right side the store will use for the true heights. */
	mas_wr_span_rewalk(wr_mas);
span_walk:
	l_mas = *mas;
	r_mas = *mas;
	r_mas.index = r_mas.last;
	mixed = mas_wr_span_walk(&l_wr, &r_wr, &l_slot, &r_slot);

	if (!wr_mas->entry) {
		if (!l_wr.content) {
			if (unlikely(ma_is_dense(l_wr.type))) {
				while (l_mas.offset &&
				       !mas_slot_locked(&l_mas, l_wr.slots,
							l_mas.offset - 1))
					l_mas.offset--;
				l_wr.r_min = l_mas.min + l_mas.offset;
			}
			if (l_wr.r_min < mas->index)
				mas->index = l_wr.r_min;
		}
		if (!r_wr.content && r_wr.r_max > last) {
			last = r_wr.r_max;
			/*
			 * The NULL ends the node, so the store's right side is the
			 * node after it: size from there.
			 */
			if (last == r_mas.max && last < mas_tree_max(mas)) {
				mas->last = last + 1;
				if (!mte_is_leaf(mas->node) &&
				    mas->last <= mas->max)
					goto span_walk;
				goto walk;
			}
		}

		/* Growing left into the previous node may move the span up. */
		if (l_wr.content && !l_mas.offset &&
		    l_mas.index == l_wr.r_min && l_mas.index &&
		    mas_prev_is_null(&l_mas)) {
			mas->index = l_mas.index;
			if (!mte_is_leaf(mas->node) &&
			    mas->index >= mas->min) {
				mas->offset = 0;
				goto span_walk;
			}
			goto walk;
		}
	}
	mas->last = last;

	if (mas_wr_span_rebalance(wr_mas, &l_wr, &r_wr, l_slot, r_slot, mixed))
		return wr_rebalance;

	/* A dense leaf can hold three range leaves of entries. */
	if (mixed || ma_is_dense(l_wr.type) || ma_is_dense(r_wr.type))
		wr_mas->span_nodes = 3;
	else if (l_mas.offset == l_mas.end &&
		 l_mas.end == mt_slots[l_wr.type] - 1 &&
		 !r_mas.offset && r_mas.end == mt_slots[r_wr.type] - 1 &&
		 l_wr.r_min < mas->index &&
		 (wr_mas->entry || (l_wr.content && r_wr.content)))
		wr_mas->span_nodes = 3;
	else
		wr_mas->span_nodes = 2;

	return wr_spanning_store;
}

/*
 * mas_wr_extend_null_span() - Extend a NULL store into neighbouring NULL nodes
 * and set up a spanning store if it crosses node boundaries.
 *
 * Return: Spanning/rebalance store type, or wr_invalid if still local.
 */
static noinline enum store_type mas_wr_extend_null_span(struct ma_wr_state *wr_mas,
							bool check_next,
							bool check_prev)
{
	struct ma_state *mas = wr_mas->mas;
	bool spanning = false;

	if (check_next && mas->max != mas_tree_max(mas))
		spanning = mas_next_is_null(mas);
	if (check_prev && mas->index)
		spanning |= mas_prev_is_null(mas);

	/* The store spans: its range and nodes are settled as for any other. */
	if (spanning)
		return mas_wr_span_setup(wr_mas);

	return wr_invalid;
}

static noinline enum store_type mas_wr_extend_null(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	bool check_next = false, check_prev = false;

	if (!wr_mas->slots[wr_mas->offset_end]) {
		/* If this one is null, the next and prev are not */
		mas->last = wr_mas->end_piv;
	} else if (mas->last == wr_mas->end_piv) {
		if (mas->end == wr_mas->offset_end) {
			check_next = true;
		} else if (!wr_mas->slots[wr_mas->offset_end + 1]) {
			wr_mas->offset_end++;
			if (wr_mas->offset_end == mas->end)
				mas->last = mas->max;
			else
				mas->last = wr_piv(wr_mas, wr_mas->offset_end);
			wr_mas->end_piv = mas->last;
		}
	}

	if (!wr_mas->content) {
		/* If this one is null, the next and prev are not */
		mas->index = wr_mas->r_min;
	} else if (mas->index == wr_mas->r_min) {
		/* Check prev slot if we are overwriting the start */
		if (!mas->offset) {
			check_prev = true;
		} else if (!wr_mas->slots[mas->offset - 1]) {
			mas->offset--;
			wr_mas->r_min = mas->index =
				mas_safe_min(mas, wr_mas->node, wr_mas->type,
					     mas->offset);
			wr_mas->r_max = wr_piv(wr_mas, mas->offset);
		}
	}

	if (unlikely(check_next || check_prev))
		return mas_wr_extend_null_span(wr_mas, check_next, check_prev);

	return wr_invalid;
}

static void mas_wr_dense_end_piv(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	void __rcu **slots = wr_mas->slots;
	unsigned char offset = mas->end;

	if (mas->last - mas->min < offset)
		offset = mas->last - mas->min;

	if (!mas_slot_locked(mas, slots, offset)) {
		while (offset < mas->end &&
		       !mas_slot_locked(mas, slots, offset + 1))
			offset++;
	}

	wr_mas->offset_end = offset;
	wr_mas->end_piv = mas->min + offset;
}

static void mas_wr_dense_slot(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;

	mas->offset = mas->index - mas->min;
	wr_mas->offset_end = mas->offset;
	wr_mas->r_min = wr_mas->r_max = wr_mas->end_piv = mas->index;
	wr_mas->content = mas_slot_locked(mas, wr_mas->slots, mas->offset);
}

static inline void mas_wr_end_piv(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char offset = wr_mas->offset_end;
	unsigned char end = mas->end;
	u64 rel;

	if (unlikely(ma_is_dense(wr_mas->type))) {
		mas_wr_dense_end_piv(wr_mas);
		if (mas->store_type == wr_exact_fit)
			mas_wr_dense_slot(wr_mas);

		return;
	}

	if (likely(mas->last <= wr_mas->r_max)) {
		wr_mas->end_piv = wr_mas->r_max;
		return;
	}

	/* The pivots are deltas from the node minimum; the width is read once. */
	rel = mas->last - mas->min;
	if (node_is_32b(wr_mas->type)) {
		u32 *pivots = wr_mas->pivots32;

		while (offset < end && rel > pivots[offset])
			offset++;
		wr_mas->end_piv = offset < end ? mas->min + pivots[offset] :
						 mas->max;
	} else {
		u64 *pivots = wr_mas->pivots;

		while (offset < end && rel > pivots[offset])
			offset++;
		wr_mas->end_piv = offset < end ? mas->min + pivots[offset] :
						 mas->max;
	}
	wr_mas->offset_end = offset;
}

static inline unsigned char mas_wr_new_end(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char new_end = mas->end + 2;

	new_end -= wr_mas->offset_end - mas->offset;
	if (wr_mas->r_min == mas->index)
		new_end--;

	if (wr_mas->end_piv == mas->last)
		new_end--;

	return new_end;
}

/*
 * mas_wr_dense_type() - Determine store type for a write inside a dense leaf.
 */
static noinline enum store_type mas_wr_dense_type(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	enum maple_type leaf = mt_leaf_type(mas->tree);
	void __rcu **slots = wr_mas->slots;
	unsigned char count, values = 0, i;
	bool spanning = false;
	unsigned char new_count;

	mas_wr_dense_end_piv(wr_mas);
	if (wr_mas->entry && mas->index == mas->last) {
		mas_wr_dense_slot(wr_mas);
		return wr_exact_fit;
	}

	if (!wr_mas->entry) {
		/* A NULL takes in the NULLs beside it, as in a range leaf. */
		if (!wr_mas->content) {
			mas->index = wr_mas->r_min;
		} else if (!mas->offset) {
			if (mas->index)
				spanning = mas_prev_is_null(mas);
		} else if (!mas_slot_locked(mas, slots, mas->offset - 1)) {
			while (mas->offset &&
			       !mas_slot_locked(mas, slots, mas->offset - 1))
				mas->offset--;

			wr_mas->r_min = mas->index = mas->min + mas->offset;
		}

		if (!mas_slot_locked(mas, slots, wr_mas->offset_end)) {
			mas->last = wr_mas->end_piv;
		} else if (wr_mas->offset_end == mas->end) {
			if (mas->max != mas_tree_max(mas))
				spanning |= mas_next_is_null(mas);
		} else if (!mas_slot_locked(mas, slots,
					    wr_mas->offset_end + 1)) {
			while (wr_mas->offset_end < mas->end &&
			       !mas_slot_locked(mas, slots,
						wr_mas->offset_end + 1))
				wr_mas->offset_end++;

			wr_mas->end_piv = mas->min + wr_mas->offset_end;
			mas->last = wr_mas->end_piv;
		}

		if (spanning)
			return mas_wr_span_setup(wr_mas);
	}

	count = ma_dense_count(mas->tree, slots, mas->offset,
			       wr_mas->offset_end);
	for (i = mas->offset; i <= wr_mas->offset_end; i++) {
		if (mas_slot_locked(mas, slots, i))
			values++;
	}

	new_count = ma_dense_count(mas->tree, slots, 0, mas->end) +
		    1 - count;
	if (wr_mas->r_min < mas->index)
		new_count++;

	if (wr_mas->end_piv > mas->last)
		new_count++;

	if (!wr_mas->entry && new_count >= mt_slots[leaf] && values <= 1) {
		for (i = mas->offset; values && i <= wr_mas->offset_end; i++) {
			if (mas_slot_locked(mas, slots, i)) {
				mas->index = mas->last = mas->min + i;
				break;
			}
		}

		mas_wr_dense_slot(wr_mas);
		return wr_exact_fit;
	}

	if (new_count <= mt_min_slots[leaf])
		return wr_rebalance;

	if (wr_mas->entry && new_count > mt_slots[leaf])
		return wr_split_store;

	return wr_node_store;
}

/*
 * mas_wr_dense_null_range() - Set @mas->index..@mas->last to the coalesced
 * NULL run around @mas->offset.
 */
static void mas_wr_dense_null_range(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	void __rcu **slots = wr_mas->slots;
	unsigned char i = mas->offset;

	while (i && !mas_slot_locked(mas, slots, i - 1))
		i--;

	mas->index = mas->min + i;
	i = mas->offset;
	while (i < mas->end && !mas_slot_locked(mas, slots, i + 1))
		i++;

	mas->last = mas->min + i;
}

static __always_inline void
ma_wr_exact_fit(struct ma_wr_state *wr_mas, bool check_dense, bool check_marks,
		bool inline_parents)
{
	struct ma_state *mas = wr_mas->mas;
	bool null_changed = !!wr_mas->entry ^ !!wr_mas->content;
	u8 lost = 0;

	rcu_assign_pointer(wr_mas->slots[mas->offset], wr_mas->entry);
	if (!null_changed)
		return;

	if (!wr_mas->entry) {
		if (check_dense && unlikely(ma_is_dense(wr_mas->type)))
			mas_wr_dense_null_range(wr_mas);
		if (check_marks)
			lost = mas_wr_clear_marks(wr_mas);
	}

	if (inline_parents)
		mas_wr_update_parents(wr_mas, lost);
	else
		mas_wr_update_parents_out(wr_mas, lost);
}

static inline void mas_wr_exact_fit(struct ma_wr_state *wr_mas)
{
	ma_wr_exact_fit(wr_mas, true, true, true);
}

/*
 * mas_wr_append() - Append to the last range of a leaf node.
 * @wr_mas: the maple write state
 *
 * RCU callers must check ma_wr_can_inplace_rcu() first.
 */
static noinline void mas_wr_append(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	void __rcu **slots;
	unsigned char end = mas->end;
	unsigned char new_end = mas_wr_new_end(wr_mas);
	bool in_rcu = mt_in_rcu(mas->tree);
	u8 *marks = NULL;
	u8 entry_marks = 0;
	struct ma_seq_guard g = { };

	/*
	 * The store is within the last range, so the new entry gets the marks
	 * of that range unless it is NULL.  The remnants keep the marks.
	 */
	if (mt_has_marks(mas->tree)) {
		marks = ma_marks(wr_mas->node, wr_mas->type);
		if (wr_mas->entry)
			entry_marks = marks[end];
	}

	if (in_rcu)
		g = ma_seq_write_begin(ma_meta(wr_mas->node, wr_mas->type),
				       end);

	if (new_end < mt_pivots[wr_mas->type]) {
		wr_set_piv(wr_mas, new_end, wr_piv(wr_mas, end));
		if (in_rcu)
			WRITE_ONCE(g.meta->end, new_end);
		else
			ma_set_meta(wr_mas->node, wr_mas->type, 0, new_end);
	}

	slots = wr_mas->slots;
	if (new_end == end + 1) {
		if (mas->last == wr_mas->r_max) {
			/* Append to end of range */
			rcu_assign_pointer(slots[new_end], wr_mas->entry);
			wr_set_piv(wr_mas, end, mas->index - 1);
			mas->offset = new_end;
			if (marks)
				WRITE_ONCE(marks[new_end], entry_marks);
		} else {
			/* Append to start of range */
			rcu_assign_pointer(slots[new_end], wr_mas->content);
			wr_set_piv(wr_mas, end, mas->last);
			rcu_assign_pointer(slots[end], wr_mas->entry);
			if (marks) {
				WRITE_ONCE(marks[new_end], marks[end]);
				WRITE_ONCE(marks[end], entry_marks);
			}
		}
	} else {
		/* Append to the range without touching any boundaries. */
		rcu_assign_pointer(slots[new_end], wr_mas->content);
		wr_set_piv(wr_mas, end + 1, mas->last);
		rcu_assign_pointer(slots[end + 1], wr_mas->entry);
		wr_set_piv(wr_mas, end, mas->index - 1);
		mas->offset = end + 1;
		if (marks) {
			WRITE_ONCE(marks[new_end], marks[end]);
			WRITE_ONCE(marks[end + 1], entry_marks);
		}
	}

	if (in_rcu)
		ma_seq_write_end(mas, g);
	else
		mas_leaf_set_seq(mas, wr_mas->node, wr_mas->type);

	if (!wr_mas->content || !wr_mas->entry)
		mas_wr_update_parents(wr_mas, 0);

	mas->end = new_end;
	trace_ma_write(TP_FCT, mas, new_end, wr_mas->entry);
}

/* Are the first @count entries of the sources single indexes or NULLs? */
static bool cp_singles(struct maple_copy *cp, struct maple_tree *mt, u64 min,
		unsigned char count)
{
	struct cp_iter it;
	u64 first;
	bool null;

	cp_iter_start(&it, cp, min);
	while (count--) {
		first = it.next;
		if (cp_iter_next(cp, mt, &it, &null) != first && !null)
			return false;
	}

	return true;
}

/*
 * cp_fits_dense() - Does the data of a leaf that is being split fit one dense
 * leaf?
 * @cp: The maple copy node
 * @wr_mas: The maple write state of the leaf
 * @sib: The sibling, which is not used
 *
 * The range of the leaf must fit the slots of a dense leaf and every entry must
 * be a single index or a NULL.  The range rules most leaves out at once.
 */
static noinline bool cp_fits_dense(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib)
{
	struct ma_state *mas = wr_mas->mas;

	if (mas->max - mas->min >= mt_slots[mt_dense_type(mas->tree)])
		return false;

	sib->end = 0;
	multi_src_setup(cp, wr_mas, wr_mas, sib);
	return cp_singles(cp, mas->tree, mas->min, cp->data);
}

/* Is the child at @offset of @parent a dense leaf?  Its slot says the type. */
static inline bool mas_child_dense(struct ma_state *parent, unsigned char offset)
{
	void __rcu **slots = ma_slots(mas_mn(parent),
				      mas_node_type(parent, parent->node));

	return mte_base_type(mas_slot_locked(parent, slots, offset)) ==
	       maple_dense;
}

/*
 * push_dense_left() - Try pushing leading singletons/NULLs into a left dense
 * sibling on split (must still stay two nodes).
 */
static noinline bool push_dense_left(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib, struct ma_state *parent)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char need, slots;
	struct cp_iter it;
	u64 first, last;
	bool null;

	if (mte_is_root(mas->node) || !parent->offset ||
	    !mas_child_dense(parent, parent->offset - 1))
		return false;

	*sib = *parent;
	sib->offset--;
	mas_descend(sib);
	sib->end = 0;
	slots = mt_slots[mas_node_type(sib, sib->node)];
	if (mas->max - sib->min < slots)
		return false;

	multi_src_setup(cp, wr_mas, wr_mas, sib);
	cp_iter_start(&it, cp, mas->min);
	for (need = cp->data - mt_slots[wr_mas->type]; need; need--) {
		first = it.next;
		last = cp_iter_next(cp, mas->tree, &it, &null);
		if ((!null && first != last) || last - sib->min >= slots)
			return false;
	}

	sib->end = mas_data_end(sib);
	return true;
}

/*
 * push_dense_right() - As push_dense_left(), pushing trailing entries right
 * while keeping the left node within its valid width.
 */
static noinline bool push_dense_right(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib, struct ma_state *parent)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char slots, cap, k;
	struct cp_iter it;
	u64 first, last;
	bool null;

	if (mte_is_root(mas->node) || parent->offset >= parent->end ||
	    !mas_child_dense(parent, parent->offset + 1))
		return false;

	*sib = *parent;
	sib->offset++;
	mas_descend(sib);
	sib->end = 0;
	slots = mt_slots[mas_node_type(sib, sib->node)];
	cap = mt_slots[node_born_type(mt_leaf_type(mas->tree),
				      mas->max - mas->min)];
	if (sib->max - mas->min < slots || cp->data <= cap)
		return false;

	multi_src_setup(cp, wr_mas, wr_mas, sib);
	cp_iter_start(&it, cp, mas->min);
	for (k = 0; k < cp->data; k++) {
		first = it.next;
		last = cp_iter_next(cp, mas->tree, &it, &null);
		if (k < cap)
			continue;

		if ((!null && first != last) || sib->max - first >= slots)
			return false;
	}

	sib->end = mas_data_end(sib);
	return true;
}

/* merge_dense() - Try merging @wr_mas with an adjacent dense/range sibling. */
static noinline bool merge_dense(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib, struct ma_state *parent)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char slots = mt_slots[mt_dense_type(mas->tree)];

	if (mte_is_root(mas->node) || mas->max - mas->min >= slots)
		return false;

	if (parent->offset) {
		*sib = *parent;
		sib->offset--;
		mas_descend(sib);
		sib->end = mas_data_end(sib);
		if (mas->max - sib->min < slots) {
			multi_src_setup(cp, wr_mas, wr_mas, sib);
			if (cp_singles(cp, mas->tree, sib->min,
				       cp->data + mas_data_count(sib)))
				return true;
		}
	}

	if (parent->offset < parent->end) {
		*sib = *parent;
		sib->offset++;
		mas_descend(sib);
		sib->end = mas_data_end(sib);
		if (sib->max - mas->min < slots) {
			multi_src_setup(cp, wr_mas, wr_mas, sib);
			if (cp_singles(cp, mas->tree, mas->min,
				       cp->data + mas_data_count(sib)))
				return true;
		}
	}

	sib->end = 0;
	return false;
}

/*
 * data_fits() - True if @cp data plus @sib might fit into two nodes.
 */
static bool data_fits(struct ma_state *sib, struct ma_state *mas,
		struct maple_copy *cp)
{
	enum maple_type type = mas_node_type(mas, mas->node);
	enum maple_type stype = mas_node_type(sib, sib->node);
	unsigned char new_data;
	unsigned char space;
	unsigned char end;
	u64 span;

	/* Data is not pushed into or out of a dense leaf. */
	if (ma_is_dense(type) || ma_is_dense(stype))
		return false;

	if (sib->max < mas->min)
		span = mas->max - sib->min;
	else
		span = sib->max - mas->min;

	if (span > U32_MAX && !node_is_32b(type) && !node_is_32b(stype))
		type = node_transition_type(type);
	else
		type = node_born_type(type, 0);

	end = sib->end;
	new_data = end + 1 + cp->data;
	space = 2 * mt_slots[type];
	if (new_data > space)
		return false;

	/* Off by one by design to keep a spare slot and reduce split jitter. */
	if (new_data < space)
		return true;

	return false;
}

/*
 * push_sized() - Try sizing @cp plus @sib into destinations.
 *
 * Splits must not collapse two nodes into one (parent is not rebalanced) or
 * require three nodes.
 */
static bool push_sized(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib, bool allow_merge)
{
	unsigned char data = cp->data;

	cp->data += mas_data_count(sib);
	cp_size(cp, wr_mas, sib);
	if (cp->d_count == 2 || (allow_merge && cp->d_count == 1))
		return true;

	cp->data = data;
	return false;
}

/*
 * push_data_sib() - Push @cp into left then right sibling; sets @sib->end to 0
 * if no sibling is used.
 */
static noinline bool push_data_sib(struct maple_copy *cp, struct ma_wr_state *wr_mas,
		struct ma_state *sib, struct ma_state *parent, bool allow_merge)
{
	struct ma_state *mas = wr_mas->mas;

	if (mte_is_root(mas->node))
		goto no_push;

	*sib = *parent;
	if (sib->offset) {
		sib->offset--;
		mas_descend(sib);
		sib->end = mas_data_end(sib);
		if (data_fits(sib, mas, cp) &&
		    push_sized(cp, wr_mas, sib, allow_merge))
			return true;

		*sib = *parent;
	}

	if (sib->offset >= sib->end)
		goto no_push;

	sib->offset++;
	mas_descend(sib);
	sib->end = mas_data_end(sib);
	if (data_fits(sib, mas, cp) &&
	    push_sized(cp, wr_mas, sib, allow_merge))
		return true;

no_push:
	sib->end = 0;
	return false;
}

/*
 * cp_data() - Collect source data, pull in a sibling if needed/possible, and
 * size destinations.  Sets @sib->end to 0 if no sibling is used.
 */
static inline void cp_data(struct maple_copy *cp,
		struct ma_wr_state *wr_mas, struct ma_state *sib,
		struct ma_state *parent, bool can_shrink)
{
	cp_data_calc(cp, wr_mas, wr_mas);
	sib->end = 0;
	if (cp->data > mt_slots[wr_mas->type]) {
		if (ma_is_leaf(wr_mas->type)) {
			struct ma_state *mas = wr_mas->mas;

			if (unlikely(mas->max - mas->min <
				     mt_slots[mt_dense_type(mas->tree)])) {
				if (can_shrink &&
				    merge_dense(cp, wr_mas, sib, parent))
					goto use_sib;

				if (cp_fits_dense(cp, wr_mas, sib))
					goto size;
			}

			if (!mte_is_root(mas->node) &&
			    ((parent->offset &&
			      unlikely(mas_child_dense(parent,
						       parent->offset - 1)) &&
			      push_dense_left(cp, wr_mas, sib, parent)) ||
			     (parent->offset < parent->end &&
			      unlikely(mas_child_dense(parent,
						       parent->offset + 1)) &&
			      push_dense_right(cp, wr_mas, sib, parent))))
				goto use_sib;
		}

		if (push_data_sib(cp, wr_mas, sib, parent, can_shrink))
			return;

		goto size;
	}

	if (can_shrink && cp->data <= mt_min_slots[wr_mas->type] &&
	    (wr_mas->mas->min != 0 ||
	     wr_mas->mas->max != mas_tree_max(wr_mas->mas))) {
		rebalance_sib(parent, sib);
		goto use_sib;
	}

	goto size;

use_sib:
	cp->data += mas_data_count(sib);
size:
	cp_size(cp, wr_mas, sib);
}

/*
 * mas_wr_rebalance_span() - Leaf pass for a 1-generation adjacent-leaf span
 * converted to wr_rebalance by mas_wr_span_rebalance().
 */
static noinline void mas_wr_rebalance_span(struct maple_copy *cp,
		struct ma_wr_state *wr_mas, struct ma_state *sib,
		struct ma_state *parent)
{
	struct ma_state *mas = wr_mas->mas;
	struct ma_state r_mas;
	struct ma_wr_state r_wr_mas = {
		.mas = &r_mas,
		.entry = wr_mas->entry,
	};

	mas_ascend(parent);
	parent->end = mas_data_end(parent);
	r_mas = *parent;
	r_mas.offset++;
	mas_descend(&r_mas);
	r_mas.index = r_mas.last = mas->last;
	r_mas.offset = 0;
	mas_wr_walk_descend(&r_wr_mas);
	r_wr_mas.content = mas_slot_locked(&r_mas, r_wr_mas.slots,
					   r_mas.offset);
	r_wr_mas.end_piv = r_wr_mas.r_max;
	if (!wr_mas->entry) {
		mas_extend_spanning_null(wr_mas, &r_wr_mas);
		mas->last = r_mas.last;
	}
	cp_leaf_init(cp, mas, wr_mas, &r_wr_mas);
	cp_data_calc(cp, wr_mas, &r_wr_mas);
	sib->end = 0;
	multi_src_setup(cp, wr_mas, &r_wr_mas, sib);
	dst_setup(cp, mas, wr_mas->type, mas->min, !wr_mas->entry, true);
	cp_data_write(cp, mas, mas->min);
	*sib = r_mas;
}

/* cp_write() - Shared split and rebalance ascent loop. */
static noinline void cp_write(struct ma_wr_state *wr_mas, bool can_shrink)
{
	struct ma_state parent;
	struct ma_state *mas = wr_mas->mas;
	struct maple_copy cp;
	struct ma_state sib;

	parent = *mas;
	if (can_shrink && unlikely(mas->last > mas->max)) {
		mas_wr_rebalance_span(&cp, wr_mas, &sib, &parent);
		if (!cp_ascend(&cp, wr_mas, &sib, &parent))
			goto done;
	} else {
		cp_leaf_init(&cp, mas, wr_mas, wr_mas);
	}

	do {
		if (!mte_is_root(parent.node)) {
			mas_ascend(&parent);
			parent.end = mas_data_end(&parent);
		}
		cp_data(&cp, wr_mas, &sib, &parent, can_shrink);
		cp_data_write(&cp, mas, cp_data_min(mas, &sib));
	} while (cp_ascend(&cp, wr_mas, &sib, &parent));
done:
	mas_wmb_replace(mas, &cp);
}

/*
 * mas_wr_split() - Expand one node into two
 * @wr_mas: The write maple state
 */
static noinline void mas_wr_split(struct ma_wr_state *wr_mas)
{
	trace_ma_write(TP_FCT, wr_mas->mas, 0, wr_mas->entry);
	cp_write(wr_mas, false);
}

/*
 * mas_wr_rebalance() - Insufficient data in one node needs to either get data
 * from a sibling or absorb a sibling all together.
 * @wr_mas: The write maple state
 *
 * Rebalance is different than a spanning store in that the write state is
 * already at the leaf node that's being altered.
 */
static noinline void mas_wr_rebalance(struct ma_wr_state *wr_mas)
{
	trace_ma_op(TP_FCT, wr_mas->mas);
	cp_write(wr_mas, true);
}

/*
 * mas_wr_store_entry() - Internal call to store a value
 * @wr_mas: The maple write state
 */
static inline void mas_wr_store_entry(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;

	switch (mas->store_type) {
	case wr_exact_fit:
		mas_wr_exact_fit(wr_mas);
		break;
	case wr_append:
		mas_wr_append(wr_mas);
		break;
	case wr_slot_store:
		mas_wr_slot_store(wr_mas);
		break;
	case wr_node_store:
		if (unlikely(ma_is_dense(wr_mas->type)))
			mas_wr_split(wr_mas);
		else
			mas_wr_node_store(wr_mas);
		break;
	case wr_spanning_store:
		mas_wr_spanning_store(wr_mas);
		break;
	case wr_split_store:
		mas_wr_split(wr_mas);
		break;
	case wr_rebalance:
		mas_wr_rebalance(wr_mas);
		break;
	case wr_new_root:
		mas_new_root(mas, wr_mas->entry);
		break;
	case wr_store_root:
		mas_store_root(mas, wr_mas->entry);
		break;
	case wr_invalid:
		MT_BUG_ON(mas->tree, 1);
	}
}

static inline void mas_wr_prealloc_setup(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;

	if (!mas_is_active(mas)) {
		if (mas_is_start(mas))
			goto set_content;

		if (unlikely(mas_is_err(mas)))
			return;

		goto reset;
	}

	/*
	 * A less strict version of mas_is_span_wr() where we allow spanning
	 * writes within this node.  This is to stop partial walks in
	 * mas_prealloc() from being reset.
	 */
	if (mas->last > mas->max || !mte_is_leaf(mas->node))
		goto reset;

	if (wr_mas->entry)
		goto set_content;

	if (mas->last == mas->max)
		goto reset;

	goto set_content;

reset:
	mas_reset(mas);
set_content:
	mas_wr_start(wr_mas);
}

/**
 * mas_prealloc_calc() - Calculate number of nodes needed for a
 * given store operation
 * @wr_mas: The maple write state
 * @entry: The entry to store into the tree
 *
 * Always inlined: a store that needs no node must not pay a call to learn it.
 *
 * Return: Number of nodes required for preallocation.
 */
static __always_inline void mas_prealloc_calc(struct ma_wr_state *wr_mas,
		void *entry)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char height = mas_mt_height(mas);
	int ret = height * 3 + 1;
	unsigned char delta = height - wr_mas->vacant_height;

	switch (mas->store_type) {
	case wr_exact_fit:
	case wr_append:
	case wr_slot_store:
		ret = 0;
		break;
	case wr_spanning_store:
		if (wr_mas->sufficient_height < wr_mas->vacant_height)
			ret = (height - wr_mas->sufficient_height) *
			      wr_mas->span_nodes + 1;
		else
			ret = delta * wr_mas->span_nodes + 1;
		break;
	case wr_split_store:
		ret = delta * 2 + 1;
		/*
		 * A dense leaf can become three leaves, which a parent with one
		 * free slot cannot take.
		 */
		if (unlikely(ma_is_dense(wr_mas->type)))
			ret = height * 2 + 2;
		break;
	case wr_rebalance:
		if (wr_mas->sufficient_height < wr_mas->vacant_height)
			ret = (height - wr_mas->sufficient_height) * 2 + 1;
		else
			ret = delta * 2 + 1;
		break;
	case wr_node_store:
		if (ma_is_dense(wr_mas->type))
			ret = 1;
		else if (mt_in_rcu(mas->tree) &&
			 !ma_wr_can_inplace_rcu(wr_mas, mas_wr_new_end(wr_mas)))
			ret = 1;
		else
			ret = 0;
		break;
	case wr_new_root:
		ret = entry ? 1 : 0;
		break;
	case wr_store_root:
		if (likely((mas->last != 0) || (mas->index != 0)))
			ret = 1;
		else if (((unsigned long) (entry) & 3) == 2)
			ret = 1;
		else if (mt_has_marks(mas->tree))
			ret = 1;
		else
			ret = 0;
		break;
	case wr_invalid:
		WARN_ON_ONCE(1);
	}

	mas->node_request = ret;
}

/*
 * mas_wr_dense_merge() - Quick index-span check for whether a split leaf can
 * merge with a sibling into one dense leaf.  noinline for stack frame size.
 */
static noinline bool mas_wr_dense_merge(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char slots = mt_slots[mt_dense_type(mas->tree)];
	struct ma_state parent;
	struct maple_node *node;
	enum maple_type type;

	if (mte_is_root(mas->node))
		return false;

	parent = *mas;
	mas_ascend(&parent);
	node = mas_mn(&parent);
	type = mas_node_type(&parent, parent.node);
	if (parent.offset &&
	    mas->max - mas_safe_min(&parent, node, type, parent.offset - 1) <
	    slots)
		return true;

	if (parent.offset < mas_data_end(&parent) &&
	    mas_safe_pivot(&parent, node, type, parent.offset + 1) - mas->min <
	    slots)
		return true;

	return false;
}

/*
 * mas_wr_store_type() - Determine the store type for a given
 * store operation.
 * @wr_mas: The maple write state
 *
 * Return: the type of store needed for the operation
 */
static inline enum store_type mas_wr_store_type(struct ma_wr_state *wr_mas)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char new_end;
	bool appending;
	bool in_rcu;

	if (unlikely(mas_is_none(mas) || mas_is_ptr(mas)))
		return wr_store_root;

	if (unlikely(!mas_wr_walk(wr_mas)))
		return mas_wr_span_setup(wr_mas);

	/* At this point, we are at the leaf node that needs to be altered. */
	if (unlikely(ma_is_dense(wr_mas->type)))
		return mas_wr_dense_type(wr_mas);

	mas_wr_end_piv(wr_mas);
	if (!wr_mas->entry) {
		enum store_type type = mas_wr_extend_null(wr_mas);

		/* A NULL joining a NULL in a neighbour spans them. */
		if (type != wr_invalid)
			return type;

		if (unlikely(mas_is_whole_tree(mas)))
			return wr_new_root;
	}

	if ((wr_mas->r_min == mas->index) && (wr_mas->r_max == mas->last))
		return wr_exact_fit;

	if (unlikely(mas_is_whole_tree(mas)))
		return wr_new_root;

	new_end = mas_wr_new_end(wr_mas);
	in_rcu = mt_in_rcu(mas->tree);
	appending = mas->offset == mas->end;

	/* Potential spanning rebalance collapsing a node */
	if (new_end < mt_min_slots[wr_mas->type]) {
		if (!mte_is_root(mas->node))
			return wr_rebalance;
		if (!in_rcu || ma_wr_can_inplace_rcu(wr_mas, new_end)) {
			if (appending)
				return wr_append;
			else if (mas->end == new_end &&
				 wr_mas->offset_end - mas->offset == 1)
				return wr_slot_store;
		}
		return wr_node_store;
	}

	if (new_end >= mt_slots[wr_mas->type]) {
		/* Two leaves that fit one dense leaf become one: a rebalance. */
		if (mas->max - mas->min < mt_slots[mt_dense_type(mas->tree)] &&
		    mas_wr_dense_merge(wr_mas))
			return wr_rebalance;

		return wr_split_store;
	}

	if (in_rcu && mas->end >= mt_pivots[wr_mas->type] - 1 &&
	    new_end == mas->end)
		return wr_split_store;

	if (!in_rcu || ma_wr_can_inplace_rcu(wr_mas, new_end)) {
		if (appending)
			return wr_append;
		if (new_end == mas->end)
			return wr_slot_store;
	}

	return wr_node_store;
}

/**
 * mas_wr_preallocate() - Preallocate enough nodes for a store operation
 * @wr_mas: The maple write state
 * @entry: The entry that will be stored
 *
 */
static __always_inline void mas_wr_preallocate(struct ma_wr_state *wr_mas,
					       void *entry)
{
	struct ma_state *mas = wr_mas->mas;
	u64 index = mas->index;
	u64 last = mas->last;

	mas_wr_prealloc_setup(wr_mas);
	if (unlikely(mas_is_err(mas)))
		return;

	mas->store_type = mas_wr_store_type(wr_mas);
	mas_prealloc_calc(wr_mas, entry);
	if (!mas->node_request)
		return;

	mas_alloc_nodes(mas, GFP_NOWAIT);
	if (unlikely(mas_is_err(mas)) && !entry)
		__mas_set_range(mas, index, last);
}

/**
 * mas_insert() - Internal call to insert a value
 * @mas: The maple state
 * @entry: The entry to store
 *
 * Return: %NULL or the contents that already exists at the requested index
 * otherwise.  The maple state needs to be checked for error conditions.
 */
static inline void *mas_insert(struct ma_state *mas, void *entry)
{
	MA_WR_STATE(wr_mas, mas, entry);

	/*
	 * Inserting a new range inserts either 0, 1, or 2 pivots within the
	 * tree.  If the insert fits exactly into an existing gap with a value
	 * of NULL, then the slot only needs to be written with the new value.
	 * If the range being inserted is adjacent to another range, then only a
	 * single pivot needs to be inserted (as well as writing the entry).  If
	 * the new range is within a gap but does not touch any other ranges,
	 * then two pivots need to be inserted: the start - 1, and the end.  As
	 * usual, the entry must be written.  Most operations require a new node
	 * to be allocated and replace an existing node to ensure RCU safety,
	 * when in RCU mode.  The exception to requiring a newly allocated node
	 * is when inserting at the end of a node (appending).  When done
	 * carefully, appending can reuse the node in place.
	 */
	mas_wr_start(&wr_mas);
	if (wr_mas.content)
		goto exists;

	mas_wr_preallocate(&wr_mas, entry);
	if (mas_is_err(mas))
		return NULL;

	/* Spanning overwrites, except a promoting insert above the ceiling. */
	if (mas->store_type == wr_spanning_store) {
		if (mas->last <= mas_tree_max(mas))
			goto exists;
		if (mas->index <= mas_tree_max(mas)) {
			struct ma_state l_mas = *mas;

			wr_mas.content = mtree_range_walk(&l_mas);
			if (wr_mas.content || l_mas.last < mas_tree_max(mas))
				goto exists;
		}
		goto store;
	}

	/* At this point, we are at the leaf node that needs to be altered. */
	if (mas->store_type != wr_store_root) {
		/* A dense leaf holds a NULL in every slot of its run. */
		if (unlikely(ma_is_dense(wr_mas.type)))
			wr_mas.offset_end = wr_mas.r_max - mas->min;
		else
			wr_mas.offset_end = mas->offset;

		wr_mas.end_piv = wr_mas.r_max;

		if (wr_mas.content || (mas->last > wr_mas.r_max))
			goto exists;
	}

store:
	mas_wr_store_entry(&wr_mas);
	return wr_mas.content;

exists:
	mas_set_err(mas, -EEXIST);
	return wr_mas.content;

}

/**
 * mas_alloc_cyclic() - Internal call to find somewhere to store an entry
 * @mas: The maple state.
 * @startp: Pointer to ID.
 * @range_lo: Lower bound of range to search.
 * @range_hi: Upper bound of range to search.
 * @entry: The entry to store.
 * @next: Pointer to next ID to allocate.
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * Return: 0 if the allocation succeeded without wrapping, 1 if the
 * allocation succeeded after wrapping, or -EBUSY if there are no
 * free entries.
 */
int mas_alloc_cyclic(struct ma_state *mas, u64 *startp, void *entry,
		u64 range_lo, u64 range_hi, u64 *next, gfp_t gfp)
{
	int ret;
	u64 min;

	min = range_lo;
	do {
		range_lo = max(min, *next);
		ret = mas_empty_area(mas, range_lo, range_hi, 1);
		if (ret < 0 && range_lo > min) {
			mas_reset(mas);
			ret = mas_empty_area(mas, min, range_hi, 1);
			if (ret == 0)
				ret = 1;
		}
		if (ret < 0)
			goto out;

		mas_insert(mas, entry);
	} while (mas_nomem(mas, gfp));

	if (mas_is_err(mas)) {
		ret = xa_err(mas->node);
		goto out;
	}

	if ((mas->tree->ma_flags & MT_FLAGS_ALLOC_WRAPPED) && ret == 0) {
		mas->tree->ma_flags &= ~MT_FLAGS_ALLOC_WRAPPED;
		ret = 1;
	}
	*startp = mas->index;
	*next = *startp + 1;
	if (*next == 0)
		mas->tree->ma_flags |= MT_FLAGS_ALLOC_WRAPPED;

out:
	mas_destroy(mas);
	return ret;
}
EXPORT_SYMBOL(mas_alloc_cyclic);

static __always_inline void *mas_rewalk_entry(struct ma_state *mas, u64 index)
{
	void *entry;

retry:
	mas->index = index;
	mas->last = index;
	mas->status = ma_start;
	entry = mas_state_walk(mas);
	if (mas_is_start(mas))
		goto retry;

	return entry;
}

static __always_inline void mas_rewalk(struct ma_state *mas, u64 index)
{
	mas_rewalk_entry(mas, index);
}

static inline bool mas_ceiling_overflow(struct ma_state *mas);

/*
 * mas_none_last() - Return ULONG_MAX on 32-bit unless @limit exceeds it,
 * preventing inverted ranges for u64 callers.
 */
static inline u64 mas_none_last(u64 limit)
{
#ifndef CONFIG_64BIT
	if (limit > ULONG_MAX)
		return U64_MAX;
#endif
	return ULONG_MAX;
}

/*
 * mas_extend_trailing_null() - Extend trailing NULL mas->last to ULONG_MAX on
 * 64-bit hosts when a born-32 tree ends at U32_MAX.
 */
static inline void mas_extend_trailing_null(struct ma_state *mas)
{
#ifdef CONFIG_64BIT
	if (!mas->root_64b && mas->last == U32_MAX)
		mas->last = ULONG_MAX;
#endif
}

/*
 * mas_next_no_node() - Finish a next walk that restarted into a tree without
 * nodes.
 * @mas: The inactive maple state (ma_none or ma_root)
 *
 * The arrival here is either because there is a root value or nothing.  Either
 * way, the next entry is nothing.  So set the limits and overwrite the status.
 *
 * Return: NULL
 */
static noinline void *mas_next_no_node(struct ma_state *mas)
{
	if (mas_ceiling_overflow(mas))
		return NULL;

	mas->last = mas_none_last(mas->index);
	if (mas_is_ptr(mas))
		mas->index = 1;
	else
		mas->index = 0;

	mas->status = ma_none;
	return NULL;
}

/*
 * mas_prev_no_node() - Finish a prev walk that restarted into a tree without
 * nodes.
 * @mas: The inactive maple state (ma_none or ma_root)
 * @index: The start of the range the walk left
 * @min: The lowest index to return
 *
 * The arrival here is either because there is a root value or nothing.  With
 * nothing, leave the limits mas_walk() sets for an empty tree.  A root value
 * sits at 0: stop on it as mas_prev_setup() does, unless the walk was at 0.
 *
 * Return: The root entry if @index and @min allow it, NULL otherwise.  A node
 * if the root changed again since the walk; the caller restarts.
 */
static noinline void *mas_prev_no_node(struct ma_state *mas, u64 index, u64 min)
{
	void *entry;

	mas->index = 0;
	if (mas_is_none(mas)) {
		mas->last = mas_none_last(index);
		return NULL;
	}

	mas->last = 0;
	if (!index || min)
		return NULL;

	entry = mas_root(mas);
	if (!entry) {
		mas->status = ma_none;
		mas->last = mas_none_last(index);
	}

	return entry;
}

/*
 * mas_prev_rewalk_ceiling() - Resolve mas_rewalk() stopping at the 32-bit
 * ceiling if the tree shrank back below U32_MAX while unlocked.
 */
static noinline bool mas_prev_rewalk_ceiling(struct ma_state *mas, u64 min,
					     void **entry)
{
	u64 ceiling;

	if (!mas_is_none(mas) || !mas_above_ceiling(mas, mas->index))
		return false;

	ceiling = mas_tree_max(mas);
	if (min > ceiling) {
		mas->status = ma_underflow;
		*entry = NULL;
		return true;
	}

	mas_set(mas, ceiling);
	do {
		*entry = mas_state_walk(mas);
	} while (mas_is_start(mas));
	return true;
}

static noinline int mas_leaf_seq_end_retry(struct ma_state *mas,
		struct maple_node *parent, struct maple_node *lnode,
		enum maple_type lmt, u64 min, u64 max, unsigned char *end)
{
	struct maple_metadata *meta = ma_meta(lnode, lmt);

	ma_seq_collide(lnode, lmt);
	for (;;) {
		u16 seq = READ_ONCE(meta->seq);

		if (unlikely(seq & 1)) {
			if (unlikely(ma_dead_node(lnode) ||
				     (parent && ma_dead_node(parent))))
				return 1;
			cpu_relax();
			continue;
		}
		smp_rmb();
		*end = ma_data_end(lnode, lmt, min, max);
		if (unlikely((parent && ma_dead_node(parent)) ||
			     ma_dead_node(lnode)))
			return 1;
		smp_rmb();
		if (likely(READ_ONCE(meta->seq) == seq)) {
			mas->seq = seq;
			return 0;
		}
	}
}

static inline bool ma_leaf_seq_changed(struct maple_node *node,
		enum maple_type type, u16 seq)
{
	if (IS_ENABLED(CONFIG_PREEMPT_RT) || seq == MA_SEQ_NONE)
		return false;

	smp_rmb();
	return unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq);
}

static noinline struct maple_metadata *
ma_meta_fallback(struct maple_node *lnode, enum maple_type lmt)
{
	return ma_meta(lnode, lmt);
}

static noinline unsigned char
ma_data_end_fallback(struct maple_node *node, enum maple_type mt,
		     u64 min, u64 max)
{
	return ma_data_end(node, mt, min, max);
}

static noinline void __rcu **
ma_slots_fallback(struct maple_node *node, enum maple_type mt)
{
	return ma_slots(node, mt);
}

static __always_inline struct maple_metadata *
ma_leaf_meta(struct maple_node *lnode, enum maple_type lmt)
{
	if (lmt == maple_leaf_32)
		return &lnode->mr32.meta;
	if (lmt == maple_leaf_64)
		return &lnode->mr64.meta;
	return ma_meta_fallback(lnode, lmt);
}

static __always_inline int
mas_leaf_verify_seq(struct ma_state *mas, struct maple_node *parent,
		    struct maple_node *lnode, enum maple_type lmt, u64 min,
		    u64 max, unsigned char *end)
{
	struct maple_metadata *meta = ma_leaf_meta(lnode, lmt);
	u16 seq = READ_ONCE(meta->seq);

	if (unlikely(seq & 1))
		return mas_leaf_seq_end_retry(mas, parent, lnode, lmt, min, max,
					      end);
	/* Pairs with smp_wmb() in ma_seq_write_begin(). */
	smp_rmb();
	mas->seq = seq;
	*end = READ_ONCE(meta->end);
	if (unlikely((parent && ma_dead_node(parent)) || ma_dead_node(lnode)))
		return 1;
	/* Pairs with smp_wmb() in ma_seq_write_end(). */
	smp_rmb();
	if (unlikely(READ_ONCE(meta->seq) != seq))
		return mas_leaf_seq_end_retry(mas, parent, lnode, lmt, min, max,
					      end);
	return 0;
}

static noinline int mas_leaf_read_seq_end(struct ma_state *mas,
		struct maple_node *parent, struct maple_node *lnode,
		enum maple_type lmt, u64 min, u64 max, unsigned char *end)
{
	unsigned int count;

	if (unlikely(ma_is_dense(lmt))) {
		mas->seq = MA_SEQ_NONE;
		*end = max - min;
		goto check_dead;
	}

	if (!ma_is_leaf(lmt)) {
		mas->seq = MA_SEQ_NONE;
		if (lmt == maple_arange_32)
			*end = READ_ONCE(lnode->ma32.meta.end);
		else if (lmt == maple_arange_64)
			*end = READ_ONCE(lnode->ma64.meta.end);
		else
			*end = ma_data_end_fallback(lnode, lmt, min, max);
		goto check_dead;
	}

	count = mt_pivots[lmt];
	if (node_is_32b(lmt)) {
		u32 last_piv = READ_ONCE(lnode->mr32.pivot[count - 1]);
		u32 span = max - min;

		if (last_piv < span) {
			mas->seq = MA_SEQ_NONE;
			*end = count;
			goto check_dead;
		}
		if (!IS_ENABLED(CONFIG_PREEMPT_RT) && last_piv == U32_MAX)
			return mas_leaf_verify_seq(mas, parent, lnode, lmt,
						   min, max, end);
	} else {
		u64 last_piv = READ_ONCE(lnode->mr64.pivot[count - 1]);
		u64 span = max - min;

		if (last_piv < span) {
			mas->seq = MA_SEQ_NONE;
			*end = count;
			goto check_dead;
		}
		if (!IS_ENABLED(CONFIG_PREEMPT_RT) && last_piv == U64_MAX)
			return mas_leaf_verify_seq(mas, parent, lnode, lmt,
						   min, max, end);
	}

	mas->seq = MA_SEQ_NONE;
	*end = READ_ONCE(ma_leaf_meta(lnode, lmt)->end);
check_dead:
	return unlikely((parent && ma_dead_node(parent)) || ma_dead_node(lnode));
}

static __always_inline void __rcu **
ma_internal_slots(struct maple_node *node, enum maple_type mt)
{
	if (mt == maple_arange_32)
		return node->ma32.slot;
	if (mt == maple_arange_64)
		return node->ma64.slot;
	return ma_slots_fallback(node, mt);
}

static __always_inline unsigned char
ma_internal_end(struct maple_node *node, enum maple_type mt, u64 min, u64 max)
{
	if (mt == maple_arange_32)
		return READ_ONCE(node->ma32.meta.end);
	if (mt == maple_arange_64)
		return READ_ONCE(node->ma64.meta.end);
	return ma_data_end_fallback(node, mt, min, max);
}

/*
 * mas_prev_node() - Find the prev non-null entry at the same level in the
 * tree.  The prev value will be mas->node[mas->offset] or the status will be
 * ma_none.
 * @mas: The maple state
 * @limit: The lower limit to search
 *
 * The prev node value will be mas->node[mas->offset] or the status will be
 * ma_none.
 * Return: 1 if the node is dead, 0 otherwise.
 */
static noinline int mas_prev_node(struct ma_state *mas, u64 limit)
{
	enum maple_type mt;
	int offset, level;
	void __rcu **slots;
	struct maple_node *node;
	u64 min, max;

	node = mas_mn(mas);
	if (!mas->min)
		goto no_entry;

	max = mas->min - 1;
	if (max < limit)
		goto no_entry;

	level = 0;
	do {
		if (ma_is_root(node))
			goto no_entry;

		/* Walk up. */
		if (unlikely(mas_ascend(mas)))
			return 1;
		offset = mas->offset;
		level++;
		node = mas_mn(mas);
	} while (!offset);

	offset--;
	mt = mas_node_type(mas, mas->node);
	min = mas->min;
	while (level > 1) {
		level--;
		slots = ma_internal_slots(node, mt);
		/* The child's minimum, from this node's pivot before it. */
		if (offset)
			min += ma_node_delta(node, mt, offset - 1) + 1;
		mas->node = mas_slot(mas, slots, offset);
		if (unlikely(ma_dead_node(node)))
			return 1;

		mt = mas_node_type(mas, mas->node);
		node = mas_mn(mas);
		offset = ma_internal_end(node, mt, min, max);
		if (unlikely(ma_dead_node(node)))
			return 1;
	}

	slots = ma_internal_slots(node, mt);
	if (likely(offset))
		min += ma_node_delta(node, mt, offset - 1) + 1;
	mas->node = mas_slot(mas, slots, offset);
	if (unlikely(ma_dead_node(node)))
		return 1;

	mas->min = min;
	mas->max = max;
	mt = mas_node_type(mas, mas->node);
	node = mas_mn(mas);
	if (mas_leaf_read_seq_end(mas, NULL, node, mt, min, max, &mas->end))
		return 1;

	mas->offset = mas->end;
	return 0;

no_entry:
	if (unlikely(ma_dead_node(node)))
		return 1;

	mas->status = ma_underflow;
	return 0;
}

struct ma_slot_res {
	void *entry;
	int ret;
};

struct ma_slot_step {
	void *entry;
	u64 index;
	u64 last;
	int ret;
	unsigned char offset;
};

static __always_inline bool ma_prev_dense_null_seen(struct ma_state *mas,
		void __rcu **slots, unsigned char end, unsigned char *offset,
		u64 *first)
{
	unsigned char pos = *offset;
	bool in_run = pos < end && mas->min + pos >= mas->index;

	/* A NULL is its whole run. */
	while (pos && !mt_slot(mas->tree, slots, pos - 1))
		pos--;

	*offset = pos;
	*first = mas->min + pos;
	/* The state was inside this run, so it has been seen. */
	return !in_run;
}

static __always_inline
struct ma_slot_step ma_prev_slot_step(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 min, bool empty)
{
	struct ma_pivs pivs = ma_pivs_of(node, type, mas->min);
	void __rcu **slots = ma_slots(node, type);
	unsigned char end = mas->end;
	u16 seq = mas->seq;
	bool has_seq = !IS_ENABLED(CONFIG_PREEMPT_RT) && !ma_is_dense(type) &&
		       seq != MA_SEQ_NONE;
	u64 first, last;

	if (likely(offset < end)) {
		last = ma_pivs_last(&pivs, offset);
		if (unlikely(mas->min <= min && last < min)) {
			if (has_seq) {
				smp_rmb();
				if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
					return (struct ma_slot_step) { .ret = -EAGAIN };
			}
			return (struct ma_slot_step) { .ret = -ERANGE };
		}
	} else {
		last = mas->max;
	}

	for (;;) {
		void *entry;

		first = ma_pivs_first(&pivs, offset);
		entry = mt_slot(mas->tree, slots, offset);
		if (has_seq) {
			smp_rmb();
			if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
				return (struct ma_slot_step) { .ret = -EAGAIN };
		}
		if (likely(entry))
			return (struct ma_slot_step) {
				.entry = entry,
				.index = first,
				.last = last,
				.offset = offset,
			};

		if (empty) {
			if (!ma_is_dense(type) ||
			    ma_prev_dense_null_seen(mas, slots, end, &offset,
						    &first))
				return (struct ma_slot_step) {
					.index = first,
					.last = last,
					.offset = offset,
				};
		}

		if (first <= min)
			return (struct ma_slot_step) {
				.index = first,
				.last = last,
				.offset = offset,
				.ret = -EOVERFLOW,
			};

		if (!offset)
			return (struct ma_slot_step) {
				.index = first,
				.last = last,
				.offset = 0,
				.ret = -ENOENT,
			};

		last = first - 1;
		offset--;
	}
}

static __always_inline
struct ma_slot_res ma_prev_slot_commit(struct ma_state *mas,
		struct ma_slot_step s)
{
	if (s.ret == 0 || s.ret == -ENOENT || s.ret == -EOVERFLOW) {
		mas->offset = s.offset;
		mas->index = s.index;
		mas->last = s.last;
	}
	return (struct ma_slot_res) { .entry = s.entry, .ret = s.ret };
}

static noinline struct ma_slot_res ma_prev_marked_slot(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 min, bool empty)
{
	return ma_prev_slot_commit(mas, ma_prev_slot_step(mas, node, type,
							  offset, min, empty));
}

static noinline bool mas_leaf_rewalk(struct ma_state *mas, u64 index,
		void **entry)
{
	struct maple_node *node = mas_mn(mas);
	enum maple_type type;

	if (unlikely(!mas_is_active(mas) || !mte_is_leaf(mas->node) ||
		     ma_dead_node(node) || index < mas->min ||
		     index > mas->max))
		return false;

	type = mas_node_type(mas, mas->node);
	if (ma_leaf_has_seq(node, type))
		ma_seq_collide(node, type);

	mas->index = index;
	mas->last = index;
	*entry = unlikely(mas->tree_type == MAPLE_TYPE_MARKS) ?
		 mas_range_walk_marks(mas) : mas_range_walk(mas);
	return likely(mas_is_active(mas));
}

static noinline void *mas_prev_slot_walk(struct ma_state *mas, u64 min,
		bool empty, bool cross_node)
{
	const u64 orig_index = mas->index;
	const u64 orig_last = mas->last;
	u64 save_point = orig_index;
	struct maple_node *node;
	enum maple_type type;
	unsigned char offset;
	struct ma_slot_res res;
	void *entry = NULL;

	if (cross_node)
		goto prev_node;

retry:
	node = mas_mn(mas);
	if (unlikely(ma_dead_node(node)))
		goto dead;

	if (unlikely(mas->offset > mas->end))
		goto dead;

	if (unlikely(mas->index <= min))
		goto underflow;

	if (likely(mas->offset)) {
		offset = mas->offset - 1;
	} else {
		if (!ma_is_dense(mas_node_type(mas, mas->node)) &&
		    unlikely(mas->min != mas->index))
			goto dead;
prev_node:
		if (mas->index <= min)
			goto underflow;

		if (mas_prev_node(mas, min))
			goto dead;

		if (WARN_ON_ONCE(mas_is_underflow(mas)))
			return NULL;

		offset = mas->offset;
		node = mas_mn(mas);
	}

	type = mas_node_type(mas, mas->node);
	switch (type) {
	case maple_leaf_32:
		res = ma_prev_slot_commit(mas, ma_prev_slot_step(mas, node,
					  maple_leaf_32, offset, min, empty));
		break;
	case maple_leaf_64:
		res = ma_prev_slot_commit(mas, ma_prev_slot_step(mas, node,
					  maple_leaf_64, offset, min, empty));
		break;
	case maple_dense:
		res = ma_prev_slot_commit(mas, ma_prev_slot_step(mas, node,
					  maple_dense, offset, min, empty));
		break;
	default:
		res = ma_prev_marked_slot(mas, node, type, offset, min, empty);
		break;
	}

	if (unlikely(ma_dead_node(node)))
		goto dead;
	if (unlikely(res.ret == -EAGAIN)) {
		u64 target = save_point > mas->max ? mas->max : save_point;

		if (mas_leaf_rewalk(mas, target, &entry))
			goto check_rewalk;
		goto dead;
	}

	if (res.ret == -ENOENT)
		goto prev_node;
	if (res.ret)
		goto underflow;

	if (unlikely(mas->index > mas->last || mas->index >= orig_index)) {
		u64 target = save_point > mas->max ? mas->max : save_point;

		if (mas_leaf_rewalk(mas, target, &entry))
			goto check_rewalk;
		goto dead;
	}

	return res.entry;

underflow:
	mas->status = ma_underflow;
	return NULL;

dead:
	entry = mas_rewalk_entry(mas, save_point);
	if (likely(mas_is_active(mas))) {
check_rewalk:
		if (!entry)
			mas_extend_trailing_null(mas);
		if (mas->index < orig_index && mas->last < orig_last &&
		    (entry || empty)) {
			if (unlikely(mas->last < min))
				goto underflow;
			return entry;
		}
		if (unlikely(mas->index <= min))
			goto underflow;
		save_point = mas->index;
		goto retry;
	}

	if (mas_prev_rewalk_ceiling(mas, min, &entry)) {
		if (mas_is_active(mas)) {
			if (entry || empty) {
				if (unlikely(mas->last < min))
					goto underflow;
				if (!entry)
					mas_extend_trailing_null(mas);
				return entry;
			}
			if (unlikely(mas->index <= min))
				goto underflow;
			save_point = mas->index;
			goto retry;
		}
		if (mas_is_underflow(mas))
			return NULL;
	}

	entry = mas_prev_no_node(mas, save_point, min);
	if (unlikely(xa_is_node(entry))) /* The root changed again */
		goto dead;

	return entry;
}

/*
 * mas_prev_slot() - Get the entry in the previous slot
 *
 * @mas: The maple state
 * @min: The minimum starting range
 * @empty: Can be empty
 *
 * Return: The entry in the previous slot which is possibly NULL
 */
static void *mas_prev_slot(struct ma_state *mas, u64 min, bool empty)
{
	struct ma_slot_step s;
	struct maple_node *node;
	unsigned char base;

	node = mas_mn(mas);
	if (unlikely(ma_dead_node(node) || mas->offset > mas->end))
		return mas_prev_slot_walk(mas, min, empty, false);

	if (unlikely(mas->index <= min)) {
		mas->status = ma_underflow;
		return NULL;
	}

	if (unlikely(!mas->offset || mas->tree_type == MAPLE_TYPE_MARKS))
		return mas_prev_slot_walk(mas, min, empty, false);

	base = mte_base_type(mas->node);
	if (likely(base == maple_leaf_32))
		s = ma_prev_slot_step(mas, node, maple_leaf_32,
				      mas->offset - 1, min, empty);
	else if (base == maple_leaf_64)
		s = ma_prev_slot_step(mas, node, maple_leaf_64,
				      mas->offset - 1, min, empty);
	else if (base == maple_dense)
		s = ma_prev_slot_step(mas, node, maple_dense,
				      mas->offset - 1, min, empty);
	else
		return mas_prev_slot_walk(mas, min, empty, false);

	if (unlikely(ma_dead_node(node) || s.ret == -EAGAIN))
		return mas_prev_slot_walk(mas, min, empty, false);
	if (unlikely(s.ret == -ENOENT))
		return mas_prev_slot_walk(mas, min, empty, true);

	if (unlikely(s.ret)) {
		if (s.ret == -EOVERFLOW) {
			mas->offset = s.offset;
			mas->index = s.index;
			mas->last = s.last;
		}
		mas->status = ma_underflow;
		return NULL;
	}

	if (unlikely(s.index > s.last || s.index >= mas->index))
		return mas_prev_slot_walk(mas, min, empty, false);

	mas->offset = s.offset;
	mas->index = s.index;
	mas->last = s.last;
	return s.entry;
}

/*
 * mas_next_node() - Get the next node at the same level in the tree.
 * @mas: The maple state
 * @node: The maple node
 * @max: The maximum pivot value to check.
 *
 * The next value will be mas->node[mas->offset] or the status will have
 * overflowed.
 * Return: 1 on dead node, 0 otherwise.
 */
static noinline int mas_next_node(struct ma_state *mas, struct maple_node *node,
		u64 max)
{
	u64 min, node_min;
	struct maple_enode *enode;
	struct maple_node *tmp;
	int level = 0;
	unsigned char node_end;
	enum maple_type mt;
	void __rcu **slots;

	if (mas->max >= max)
		goto overflow;

	min = mas->max + 1;
	level = 0;
	do {
		if (ma_is_root(node))
			goto overflow;

		/* Walk up. */
		if (unlikely(mas_ascend(mas)))
			return 1;

		level++;
		node = mas_mn(mas);
		mt = mas_node_type(mas, mas->node);
		node_end = ma_internal_end(node, mt, mas->min, mas->max);
		if (unlikely(ma_dead_node(node)))
			return 1;

	} while (unlikely(mas->offset == node_end));

	slots = ma_internal_slots(node, mt);
	mas->offset++;
	enode = mas_slot(mas, slots, mas->offset);
	if (unlikely(ma_dead_node(node)))
		return 1;

	node_min = mas->min;
	if (level > 1)
		mas->offset = 0;

	/* Every node from here down starts at @min. */
	while (unlikely(level > 1)) {
		level--;
		mas->node = enode;
		node = mas_mn(mas);
		node_min = min;
		mt = mas_node_type(mas, mas->node);
		slots = ma_internal_slots(node, mt);
		enode = mas_slot(mas, slots, 0);
		if (unlikely(ma_dead_node(node)))
			return 1;
	}

	if (mas->offset < mt_pivots[mt])
		mas->max = node_min + ma_node_delta(node, mt, mas->offset);
	tmp = mte_to_node(enode);
	mt = mas_node_type(mas, enode);
	if (mas_leaf_read_seq_end(mas, node, tmp, mt, min, mas->max, &mas->end))
		return 1;

	mas->node = enode;
	mas->min = min;
	return 0;

overflow:
	if (unlikely(ma_dead_node(node)))
		return 1;

	mas->status = ma_overflow;
	return 0;
}

/*
 * ma_next_slot_step() - Step to @offset in leaf @node and skip NULLs unless
 * @empty.
 *
 * Return: 0 on match, -ENOENT past leaf end, -EOVERFLOW at @max.
 */
static __always_inline
struct ma_slot_step ma_next_slot_step(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 max, bool empty)
{
	struct ma_pivs pivs = ma_pivs_of(node, type, mas->min);
	void __rcu **slots = ma_slots(node, type);
	unsigned char end = mas->end;
	u16 seq = mas->seq;
	bool has_seq = !IS_ENABLED(CONFIG_PREEMPT_RT) && !ma_is_dense(type) &&
		       seq != MA_SEQ_NONE;
	unsigned char start;
	u64 first, last;

	if (unlikely(offset > end))
		return (struct ma_slot_step) { .ret = -EAGAIN };

	if (offset) {
		u64 prev = ma_pivs_last(&pivs, offset - 1);

		/* Was at the limit, next will extend beyond */
		if (mas->max >= max && prev >= max) {
			if (has_seq) {
				smp_rmb();
				if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
					return (struct ma_slot_step) { .ret = -EAGAIN };
			}
			return (struct ma_slot_step) { .ret = -ERANGE };
		}
		first = prev + 1;
	} else {
		first = mas->min;
	}

	for (;;) {
		void *entry;

		if (likely(offset < end))
			last = ma_pivs_last(&pivs, offset);
		else
			last = mas->max;

		entry = mt_slot(mas->tree, slots, offset);
		if (has_seq) {
			smp_rmb();
			if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
				return (struct ma_slot_step) { .ret = -EAGAIN };
		}
		if (entry)
			return (struct ma_slot_step) {
				.entry = entry,
				.index = first,
				.last = last,
				.offset = offset,
			};

		if (empty) {
			if (!ma_is_dense(type))
				return (struct ma_slot_step) {
					.index = first,
					.last = last,
					.offset = offset,
				};

			/* A NULL is its whole run. */
			start = offset;
			while (offset < end &&
			       !mt_slot(mas->tree, slots, offset + 1))
				offset++;
			last = mas->min + offset;
			/* The state was inside this run, so it has been seen. */
			if (!start || mas->min + start > mas->last)
				return (struct ma_slot_step) {
					.index = first,
					.last = last,
					.offset = offset,
				};
		}

		if (last >= max)
			return (struct ma_slot_step) {
				.index = first,
				.last = last,
				.offset = offset,
				.ret = -EOVERFLOW,
			};

		/* A node may end in a NULL; carry on into the next one. */
		if (offset >= end)
			return (struct ma_slot_step) {
				.index = last + 1,
				.last = last,
				.offset = offset,
				.ret = -ENOENT,
			};

		first = last + 1;
		offset++;
	}
}

static noinline struct ma_slot_res ma_next_marked_slot(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 max, bool empty)
{
	return ma_prev_slot_commit(mas, ma_next_slot_step(mas, node, type,
							  offset, max, empty));
}

static noinline void *mas_next_slot_walk(struct ma_state *mas, u64 max,
		bool empty, bool cross_node)
{
	const u64 limit = max;
	const u64 orig_index = mas->index;
	const u64 orig_last = mas->last;
	u64 save_point = orig_last;
	struct maple_node *node;
	enum maple_type type;
	unsigned char offset;
	struct ma_slot_res res;
	void *entry;

	if (cross_node) {
		max = mas_above_ceiling(mas, limit) ? mas_tree_max(mas) : limit;
		goto next_node;
	}

retry:
	max = mas_above_ceiling(mas, limit) ? mas_tree_max(mas) : limit;
	if (unlikely(mas->last >= max)) {
		mas->status = ma_overflow;
		return NULL;
	}

	offset = mas->offset + 1;
	if (unlikely(mas->offset >= mas->end)) {
next_node:
		/* Was at the limit, next will extend beyond */
		if (mas->max >= max || mas->last >= max) {
			mas->status = ma_overflow;
			return NULL;
		}

		if (mas_next_node(mas, mas_mn(mas), max))
			goto dead;

		if (WARN_ON_ONCE(mas_is_overflow(mas)))
			return NULL;

		offset = 0;
	}

	node = mas_mn(mas);
	type = mas_node_type(mas, mas->node);
	switch (type) {
	case maple_leaf_32:
		res = ma_prev_slot_commit(mas, ma_next_slot_step(mas, node,
					  maple_leaf_32, offset, max, empty));
		break;
	case maple_leaf_64:
		res = ma_prev_slot_commit(mas, ma_next_slot_step(mas, node,
					  maple_leaf_64, offset, max, empty));
		break;
	case maple_dense:
		res = ma_prev_slot_commit(mas, ma_next_slot_step(mas, node,
					  maple_dense, offset, max, empty));
		break;
	default:
		res = ma_next_marked_slot(mas, node, type, offset, max, empty);
		break;
	}

	if (unlikely(ma_dead_node(node)))
		goto dead;
	if (unlikely(res.ret == -EAGAIN)) {
		u64 target = save_point < mas->min ? mas->min : save_point;

		if (mas_leaf_rewalk(mas, target, &entry))
			goto check_rewalk;
		goto dead;
	}

	if (res.ret == -ENOENT)
		goto next_node;
	if (res.ret) {
		mas->status = ma_overflow;
		return NULL;
	}

	if (unlikely(mas->index > mas->last || mas->last <= orig_last)) {
		u64 target = save_point < mas->min ? mas->min : save_point;

		if (mas_leaf_rewalk(mas, target, &entry))
			goto check_rewalk;
		goto dead;
	}

	if (empty && !res.entry)
		mas_extend_trailing_null(mas);
	return res.entry;

dead:
	entry = mas_rewalk_entry(mas, save_point);
	if (likely(mas_is_active(mas))) {
check_rewalk:
		if (!entry)
			mas_extend_trailing_null(mas);
		if (mas->index > orig_index && mas->last > orig_last &&
		    (entry || empty)) {
			if (unlikely(mas->index > limit)) {
				mas->status = ma_overflow;
				return NULL;
			}
			return entry;
		}
		if (unlikely(mas->last >= limit)) {
			mas->status = ma_overflow;
			return NULL;
		}
		save_point = mas->last;
		goto retry;
	}

	return mas_next_no_node(mas);
}

/*
 * mas_next_slot() - Get the entry in the next slot
 *
 * @mas: The maple state
 * @max: The maximum starting range
 * @empty: Can be empty
 *
 * Return: The entry in the next slot which is possibly NULL
 */
static void *mas_next_slot(struct ma_state *mas, u64 max, bool empty)
{
	struct ma_slot_step s;
	struct maple_node *node;
	unsigned char base;
	u64 limit = mas_above_ceiling(mas, max) ? mas_tree_max(mas) : max;

	if (unlikely(mas->last >= limit)) {
		mas->status = ma_overflow;
		return NULL;
	}

	if (unlikely(mas->offset >= mas->end ||
		     mas->tree_type == MAPLE_TYPE_MARKS))
		return mas_next_slot_walk(mas, max, empty, false);

	node = mas_mn(mas);
	base = mte_base_type(mas->node);
	if (likely(base == maple_leaf_32))
		s = ma_next_slot_step(mas, node, maple_leaf_32,
				      mas->offset + 1, limit, empty);
	else if (base == maple_leaf_64)
		s = ma_next_slot_step(mas, node, maple_leaf_64,
				      mas->offset + 1, limit, empty);
	else if (base == maple_dense)
		s = ma_next_slot_step(mas, node, maple_dense,
				      mas->offset + 1, limit, empty);
	else
		return mas_next_slot_walk(mas, max, empty, false);

	if (unlikely(ma_dead_node(node) || s.ret == -EAGAIN))
		return mas_next_slot_walk(mas, max, empty, false);
	if (unlikely(s.ret == -ENOENT))
		return mas_next_slot_walk(mas, max, empty, true);

	if (unlikely(s.ret)) {
		if (s.ret == -EOVERFLOW) {
			mas->offset = s.offset;
			mas->index = s.index;
			mas->last = s.last;
		}
		mas->status = ma_overflow;
		return NULL;
	}

	if (unlikely(s.index > s.last || s.last <= mas->last))
		return mas_next_slot_walk(mas, max, empty, false);

	mas->offset = s.offset;
	mas->index = s.index;
	mas->last = s.last;
	if (empty && !s.entry)
		mas_extend_trailing_null(mas);
	return s.entry;
}

/* The slot a gap scan of one node ends on. */
struct ma_scan {
	u64 min;
	u64 max;
	void *entry;
	unsigned char offset;
	unsigned char end;
};

/*
 * ma_rev_gap_node() - Scan @node downwards for the highest gap >= @size in
 * [@mas->index, @mas->last].
 *
 * Return: 0 with slot in @s, -ENOENT if none below @node, -EBUSY past window.
 */
static __always_inline
int ma_rev_gap_node(struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset, u64 size,
		struct ma_scan *s)
{
	bool gap_array = type == maple_arange_64 || type == maple_arange_32;
	void __rcu **slots = ma_slots(node, type);
	bool leaf = ma_is_leaf(type);
	u64 node_min = mas->min;
	u64 rel_last, rel_idx, rel_max;
	struct ma_pivs pivs;
	u64 gap, dmax, dmin, max;
	unsigned char end;
	void *entry;

	if (unlikely(mas->last < node_min))
		return -ENOENT;

	end = ma_data_end(node, type, node_min, mas->max);
	if (offset > end)
		offset = end;

	pivs = ma_pivs_of(node, type, node_min);
	if (gap_array)
		ma_pivs_gaps(&pivs, node, type);

	rel_last = mas->last - node_min;
	rel_idx = mas->index > node_min ? mas->index - node_min : 0;
	rel_max = mas->max - node_min;

	dmin = offset ? ma_pivs_delta(&pivs, offset - 1) + 1 : 0;
	/* Skip out of bounds. */
	while (rel_last < dmin) {
		if (!offset)
			return -ENOENT;
		offset--;
		dmin = offset ? ma_pivs_delta(&pivs, offset - 1) + 1 : 0;
	}

	dmax = offset < mt_pivots[type] ? ma_pivs_delta(&pivs, offset) : rel_max;
	while (rel_idx <= dmax) {
		/* A child's NULL bit says a gap is below, not its size. */
		entry = mas_slot(mas, slots, offset);
		if (gap_array)
			gap = ma_pivs_gap(&pivs, offset);
		else if (leaf ? !entry : mte_has_null(entry))
			gap = dmax - dmin + 1;
		else
			gap = 0;

		if (gap) {
			if (size <= gap && size - 1 <= rel_last - dmin)
				goto found;

			if (!gap_array && leaf) {
				/* Skip the next slot, it cannot be a gap. */
				if (offset < 2)
					return -ENOENT;

				offset -= 2;
				dmax = ma_pivs_delta(&pivs, offset);
				dmin = offset ? ma_pivs_delta(&pivs, offset - 1) + 1 : 0;
				continue;
			}
		}

		if (!offset)
			return -ENOENT;

		offset--;
		dmax = dmin - 1;
		dmin = offset ? ma_pivs_delta(&pivs, offset - 1) + 1 : 0;
	}

	return -EBUSY;

found:
	max = node_min + dmax;
	/* The gap of a node is its largest; the part above @index must do. */
	if (unlikely(size - 1 > max - mas->index))
		return -EBUSY;

	s->min = node_min + dmin;
	s->max = max;
	s->entry = entry;
	s->offset = offset;
	s->end = end;
	return 0;
}

/*
 * ma_rev_gap_dense() - ma_rev_gap_node() for a dense leaf: the highest run of
 * @size NULL slots within the window.
 */
static noinline
int ma_rev_gap_dense(struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset, u64 size,
		struct ma_scan *s)
{
	void __rcu **slots = ma_slots(node, type);
	unsigned char end = mas->max - mas->min;
	unsigned char low;
	u64 gap;

	if (offset > end)
		offset = end;

	/* The window within the leaf: its top slot to its bottom. */
	if (mas->last < mas->min)
		return -ENOENT;
	if (mas->last - mas->min < offset)
		offset = mas->last - mas->min;
	low = 0;
	if (mas->index > mas->min) {
		if (mas->index - mas->min > offset)
			return -EBUSY;
		low = mas->index - mas->min;
	}
	if (offset < low)
		return -EBUSY;

	gap = 0;
	for (;; offset--) {
		if (mas_slot(mas, slots, offset))
			gap = 0;
		else if (++gap >= size)
			break;

		if (offset == low) {
			if (mas->index >= mas->min)
				return -EBUSY;
			return -ENOENT;
		}
	}

	s->min = mas->min + offset;
	s->max = s->min + gap - 1;
	s->entry = NULL;
	s->offset = offset;
	s->end = end;
	return 0;
}

static noinline int ma_rev_gap_nonalloc(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 size, struct ma_scan *s)
{
	return ma_rev_gap_node(mas, node, type, offset, size, s);
}

/*
 * mas_rev_anode_descend() - Descend to the highest gap >= @size in window.
 * Return: true with @mas->offset at the leaf gap, false (-EBUSY on exhaustion).
 */
static bool mas_rev_anode_descend(struct ma_state *mas, u64 size)
{
	unsigned char offset = mas->offset;
	struct maple_node *node;
	enum maple_type type;
	struct ma_scan s;
	int ret;

	for (;;) {
		node = mas_mn(mas);
		type = mas_node_type(mas, mas->node);
		switch (type) {
		case maple_arange_64:
			ret = ma_rev_gap_node(mas, node, maple_arange_64, offset,
					      size, &s);
			break;
		case maple_arange_32:
			ret = ma_rev_gap_node(mas, node, maple_arange_32, offset,
					      size, &s);
			break;
		case maple_leaf_64:
			ret = ma_rev_gap_node(mas, node, maple_leaf_64, offset,
					      size, &s);
			break;
		case maple_leaf_32:
			ret = ma_rev_gap_node(mas, node, maple_leaf_32, offset,
					      size, &s);
			break;
		case maple_dense:
		case maple_mdense:
			ret = ma_rev_gap_dense(mas, node, type, offset, size, &s);
			break;
		default:
			/* The NULL bits of a tree without gaps: rare. */
			ret = ma_rev_gap_nonalloc(mas, node, type, offset, size,
						  &s);
			break;
		}

		if (ret == -ENOENT)
			goto ascend;
		if (ret)
			goto no_space;
		if (ma_is_leaf(type))
			break;

		/* descend, only happens under lock. */
		mas->node = s.entry;
		mas->min = s.min;
		mas->max = s.max;
		offset = MAPLE_NODE_SLOTS;	/* the whole child */
	}

	mas->offset = s.offset;
	mas->end = s.end;
	mas_leaf_set_seq(mas, node, type);
	if (mas->last > s.max)
		mas->last = s.max;
	return true;

ascend:
	if (!mte_is_root(mas->node))
		return false;

no_space:
	mas_set_err(mas, -EBUSY);
	return false;
}

/*
 * ma_gap_node() - Scan @node upwards for lowest gap >= @size in [index, last].
 * Return: 0 with slot in @s, -ENOENT if none below @node, -EBUSY past window.
 */
static __always_inline
int ma_gap_node(struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset, u64 size,
		struct ma_scan *s)
{
	bool gap_array = type == maple_arange_64 || type == maple_arange_32;
	void __rcu **slots = ma_slots(node, type);
	bool leaf = ma_is_leaf(type);
	struct ma_pivs pivs;
	u64 pivot, min, gap;
	unsigned char end;
	void *entry;

	pivs = ma_pivs_of(node, type, mas->min);
	if (gap_array)
		ma_pivs_gaps(&pivs, node, type);
	end = ma_data_end(node, type, mas->min, mas->max);
	pivot = 0;
	min = ma_pivs_first(&pivs, offset);
	for (; offset <= end; offset++, min = pivot + 1) {
		pivot = mas->max;
		if (offset < mt_pivots[type])
			pivot = ma_pivs_last(&pivs, offset);
		/* Not within lower bounds */
		if (mas->index > pivot)
			continue;

		/* A child's NULL bit says a gap is below, not its size. */
		entry = mas_slot(mas, slots, offset);
		if (gap_array)
			gap = ma_pivs_gap(&pivs, offset);
		else if (leaf ? !entry : mte_has_null(entry))
			gap = min(pivot, mas->last) - max(mas->index, min) + 1;
		else
			gap = 0;

		if (gap >= size) {
			s->min = min;
			s->max = pivot;
			s->entry = entry;
			s->offset = offset;
			s->end = end;
			return 0;
		}

		if (mas->last <= pivot)
			return -EBUSY;
	}

	s->offset = offset;
	return -ENOENT;
}

/*
 * ma_gap_dense() - ma_gap_node() for a dense leaf: the lowest run of @size
 * NULL slots within the window.
 */
static noinline
int ma_gap_dense(struct ma_state *mas, struct maple_node *node,
		enum maple_type type, unsigned char offset, u64 size,
		struct ma_scan *s)
{
	void __rcu **slots = ma_slots(node, type);
	unsigned char end = mas->max - mas->min;
	u64 pivot, gap;

	gap = 0;
	for (; offset <= end; offset++) {
		pivot = mas->min + offset;
		if (pivot >= mas->index && !mas_slot(mas, slots, offset)) {
			if (++gap >= size) {
				s->offset = offset + 1 - gap;
				s->min = mas->min + s->offset;
				s->max = pivot;
				s->entry = NULL;
				s->end = end;
				return 0;
			}
		} else {
			gap = 0;
		}

		if (mas->last <= pivot)
			return -EBUSY;
	}

	s->offset = offset;
	return -ENOENT;
}

static noinline int ma_gap_nonalloc(struct ma_state *mas,
		struct maple_node *node, enum maple_type type,
		unsigned char offset, u64 size, struct ma_scan *s)
{
	return ma_gap_node(mas, node, type, offset, size, s);
}

/*
 * mas_anode_descend() - Descend to lowest gap >= @size in window; on false,
 * @mas->offset sits past the node end for mas_skip_node() (-EBUSY past window).
 */
static inline bool mas_anode_descend(struct ma_state *mas, u64 size)
{
	unsigned char offset = mas->offset;
	struct maple_node *node;
	enum maple_type type;
	struct ma_scan s;
	int ret;

	for (;;) {
		node = mas_mn(mas);
		type = mas_node_type(mas, mas->node);
		switch (type) {
		case maple_arange_64:
			ret = ma_gap_node(mas, node, maple_arange_64, offset, size,
					  &s);
			break;
		case maple_arange_32:
			ret = ma_gap_node(mas, node, maple_arange_32, offset, size,
					  &s);
			break;
		case maple_leaf_64:
			ret = ma_gap_node(mas, node, maple_leaf_64, offset, size,
					  &s);
			break;
		case maple_leaf_32:
			ret = ma_gap_node(mas, node, maple_leaf_32, offset, size,
					  &s);
			break;
		case maple_dense:
		case maple_mdense:
			ret = ma_gap_dense(mas, node, type, offset, size, &s);
			break;
		default:
			/* The NULL bits of a tree without gaps: rare. */
			ret = ma_gap_nonalloc(mas, node, type, offset, size,
					      &s);
			break;
		}

		if (ret == -ENOENT) {
			/* Past the end, for mas_skip_node(). */
			mas->offset = s.offset;
			return false;
		}
		if (ret) {
			mas_set_err(mas, -EBUSY);
			return false;
		}
		if (ma_is_leaf(type))
			break;

		mas->node = s.entry;
		mas->min = s.min;
		mas->max = s.max;
		offset = 0;
	}

	mas->offset = s.offset;
	mas->end = s.end;
	mas_leaf_set_seq(mas, node, type);
	return true;
}

/**
 * mas_walk() - Search for @mas->index in the tree.
 * @mas: The maple state.
 *
 * mas->index and mas->last will be set to the range if there is a value.  If
 * mas->status is ma_none, reset to ma_start
 *
 * Return: the entry at the location or %NULL.
 */
void *mas_walk(struct ma_state *mas)
{
	void *entry;

	mas_may_init_lock_check(mas);
	mas_make_walkable(mas);
retry:
	entry = mas_state_walk(mas);
	if (mas_is_start(mas)) {
		goto retry;
	} else if (mas_is_none(mas)) {
		/* The empty tree, or the gap above a tree of 32b's ceiling. */
		mas->last = mas_none_last(mas->index);
		mas->index = mas->min;
	} else if (mas_is_ptr(mas)) {
		if (!mas->index) {
			mas->last = 0;
			return entry;
		}

		mas->last = mas_none_last(mas->index);
		mas->index = 1;
		mas->status = ma_none;
		return NULL;
	} else if (!entry && mas_is_active(mas)) {
		mas_extend_trailing_null(mas);
	}

	return entry;
}
EXPORT_SYMBOL_GPL(mas_walk);

static inline u8 *mas_marks(struct ma_state *mas)
{
	return ma_marks(mas_mn(mas), mas_node_type(mas, mas->node));
}

/*
 * mas_propagate_mark() - Walk up the tree setting the mark on the parent until
 * a parent is encountered with the mark already set.
 *
 * Uses the parent pointer directly to avoid the cost of mas_ascend().
 */
static void mas_propagate_mark(struct ma_state *mas, mt_mark_t mark)
{
	struct maple_enode *enode = mas->node;
	struct ma_parent p;
	u8 *pmarks;
	u8 val;

	while (mas_load_parent(mas, enode, &p)) {
		pmarks = ma_marks(p.node, p.type);
		val = READ_ONCE(pmarks[p.slot]);
		if (val & BIT(mark))
			break;

		WRITE_ONCE(pmarks[p.slot], val | BIT(mark));
		enode = mt_mk_node(p.node, p.type);
	}
}

static noinline int mas_active_mark_retry(struct ma_state *mas, u64 index,
		void *entry, mt_mark_t mark)
{
	for (;;) {
		struct maple_node *node;
		enum maple_type type;
		u8 *marks;
		void *cur;
		bool res;

		if (!mas_leaf_rewalk(mas, index, &cur) || cur != entry)
			return -EAGAIN;

		node = mas_mn(mas);
		type = mas_node_type(mas, mas->node);
		marks = ma_marks(node, type);
		if (!marks)
			return 0;

		res = ma_mark_test(marks, type, mas->offset, mark);
		if (unlikely(ma_dead_node(node)))
			return -EAGAIN;
		if (ma_state_has_seq(mas, type)) {
			smp_rmb();
			if (unlikely(READ_ONCE(ma_meta(node, type)->seq) !=
				     mas->seq))
				continue;
		}
		if (unlikely(mt_slot(mas->tree, ma_slots(node, type),
				     mas->offset) != entry))
			return -EAGAIN;
		return res ? 1 : 0;
	}
}

/*
 * mas_active_mark() - Read @mark on the active slot @mas->offset and verify
 * the slot did not change concurrently under RCU.
 *
 * Return: 1 if @mark is set, 0 if clear, -EAGAIN if the slot changed.
 */
static inline int mas_active_mark(struct ma_state *mas, u64 index, void *entry,
				  mt_mark_t mark)
{
	struct maple_node *node;
	enum maple_type type;
	u8 *marks;
	bool res;

	if (!mas_is_active(mas))
		return 0;

	node = mas_mn(mas);
	type = mas_node_type(mas, mas->node);
	marks = ma_marks(node, type);
	if (!marks)
		return 0;

	res = ma_mark_test(marks, type, mas->offset, mark);
	/* ma_dead_node() smp_rmb() pairs with mas_wr_clear_marks() smp_wmb(). */
	if (unlikely(ma_dead_node(node)))
		return -EAGAIN;
	if (ma_state_has_seq(mas, type)) {
		smp_rmb();
		if (unlikely(READ_ONCE(ma_meta(node, type)->seq) != mas->seq))
			return mas_active_mark_retry(mas, index, entry, mark);
	}
	if (unlikely(mt_slot(mas->tree, ma_slots(node, type), mas->offset) !=
		     entry))
		return -EAGAIN;

	return res ? 1 : 0;
}

bool mas_get_mark(struct ma_state *mas, mt_mark_t mark)
{
	u64 idx = mas->index;
	void *entry;
	int ret;

	if (mark > MT_MARK_MAX)
		return false;

	mas_may_init_lock_check(mas);
retry:
	entry = mas_walk(mas);
	if (!entry)
		return false;

	ret = mas_active_mark(mas, idx, entry, mark);
	if (unlikely(ret == -EAGAIN)) {
		mas->index = idx;
		mas->last = idx;
		mas->status = ma_start;
		goto retry;
	}

	return ret > 0;
}
EXPORT_SYMBOL_GPL(mas_get_mark);

void mas_set_mark(struct ma_state *mas, mt_mark_t mark)
{
	u8 *marks;

	if (!mt_has_marks(mas->tree) || mark > MT_MARK_MAX) {
		mas_set_err(mas, -EINVAL);
		return;
	}

	mas_lock_check(mas);
	if (!mas_walk(mas))
		return;

	marks = mas_marks(mas);
	if (!marks)
		return;

	ma_mark_set(marks, mas_node_type(mas, mas->node), mas->offset, mark);
	mas_propagate_mark(mas, mark);
}
EXPORT_SYMBOL_GPL(mas_set_mark);

void mas_clear_mark(struct ma_state *mas, mt_mark_t mark)
{
	enum maple_type type;
	void *entry;
	u8 *marks;

	if (!mt_has_marks(mas->tree) || mark > MT_MARK_MAX) {
		mas_set_err(mas, -EINVAL);
		return;
	}

	mas_lock_check(mas);
	entry = mas_walk(mas);
	if (!entry)
		return;

	type = mas_node_type(mas, mas->node);
	marks = mas_marks(mas);
	if (!marks || !ma_mark_test(marks, type, mas->offset, mark))
		return;

	ma_mark_clear(marks, type, mas->offset, mark);
	mte_update_mark(mas, mas->node, type, mark);
}
EXPORT_SYMBOL_GPL(mas_clear_mark);

static __always_inline bool mas_find_setup(struct ma_state *mas, u64 max,
					   void **entry);
static bool mas_find_rev_setup(struct ma_state *mas, u64 min, void **entry);

/*
 * mas_next_marked() - Find the next entry with @mark from @index.
 * @mas: The maple state, at a node
 * @index: The lowest index to check
 * @max: The highest index to check
 * @mark: The mark
 *
 * Each node is scanned from the slot holding @index to the one holding @max.
 * A slot without marks is passed over, one with @mark is entered, and a
 * node with no further marked slot is left for the next slot of its parent.
 * Parents hold the marks of their children, so unmarked subtrees are never
 * entered.  Under RCU, a mark may be stale (costing a visit, not a result)
 * or missed during a concurrent slot store or mark update.
 *
 * The status is ma_overflow when nothing marked is left up to @max.
 * Return: The entry or %NULL.
 */
static void *mas_next_marked(struct ma_state *mas, u64 index, u64 max,
			     mt_mark_t mark)
{
	const u64 limit = max;
	u64 min, pivot;
	struct maple_node *node;
	void __rcu **slots;
	unsigned char offset, end;
	enum maple_type type;
	u8 *marks;
	void *entry;
	u16 seq;

retry:
	max = mas_above_ceiling(mas, limit) ? mas_tree_max(mas) : limit;
	node = mas_mn(mas);
	type = mas_node_type(mas, mas->node);
	marks = ma_marks(node, type);
	slots = ma_slots(node, type);
	if (mas_leaf_read_seq_end(mas, NULL, node, type, mas->min, mas->max,
				  &end))
		goto dead;
	seq = mas->seq;

	if (index > mas->max)
		goto ascend;

	offset = 0;
	min = mas->min;
	while (offset < end) {
		pivot = mas_leaf_pivot(mas, node, type, offset);
		if (pivot >= index)
			break;

		min = pivot + 1;
		offset++;
	}

	for (; offset <= end; offset++, min = pivot + 1) {
		u8 m;

		if (offset < end)
			pivot = mas_leaf_pivot(mas, node, type, offset);
		else
			pivot = mas->max;

		if (min > max) {
			if (unlikely(!offset))
				goto dead;
			pivot = min - 1;
			offset--;
			goto overflow;
		}

		m = READ_ONCE(marks[offset]);
		if (!(m & BIT(mark)))
			continue;

		entry = mas_slot(mas, slots, offset);
		if (unlikely(ma_dead_node(node)))
			goto dead;

		if (ma_is_leaf(type)) {
			if (ma_leaf_seq_changed(node, type, seq))
				goto collide;
			if (unlikely(!entry))
				continue;

			mas->offset = offset;
			mas->index = min;
			mas->last = pivot;
			mas->end = end;
			mas->seq = seq;
			return entry;
		}

		mas->node = entry;
		mas->min = min;
		mas->max = pivot;
		goto retry;
	}

ascend:
	if (mas->max >= max || mte_is_root(mas->node)) {
		offset = end;
		pivot = mas->max;
		goto overflow;
	}

	if (unlikely(ma_dead_node(node)))
		goto dead;
	if (ma_leaf_seq_changed(node, type, seq))
		goto collide;

	index = mas->max + 1;
	if (unlikely(mas_ascend(mas)))
		goto dead;
	goto retry;

overflow:
	min = ma_is_leaf(type) ? mas_leaf_min(mas, node, type, offset) :
				 min_t(u64, max, pivot);
	if (unlikely(ma_dead_node(node)))
		goto dead;
	if (ma_leaf_seq_changed(node, type, seq))
		goto collide;

	if (ma_is_leaf(type)) {
		mas->offset = offset;
		mas->end = end;
		mas->last = pivot;
		mas->seq = seq;
	} else {
		mas->last = min;
	}
	mas->index = min;
	mas->status = ma_overflow;
	return NULL;

dead:
	mas_rewalk(mas, index);
	if (likely(mas_is_active(mas)))
		goto retry;

	return mas_next_no_node(mas);

collide:
	ma_seq_collide(node, type);
	goto retry;
}

/*
 * mas_prev_marked() - Find the previous entry with @mark down to @min.
 * Mirror of mas_next_marked(); sets ma_underflow if none found.
 */
static void *mas_prev_marked(struct ma_state *mas, u64 last, u64 min,
			     mt_mark_t mark)
{
	u64 low, pivot;
	struct maple_node *node;
	void __rcu **slots;
	unsigned char offset, end;
	enum maple_type type;
	u8 *marks;
	void *entry;
	u16 seq;

retry:
	node = mas_mn(mas);
	type = mas_node_type(mas, mas->node);
	marks = ma_marks(node, type);
	slots = ma_slots(node, type);
	if (mas_leaf_read_seq_end(mas, NULL, node, type, mas->min, mas->max,
				  &end))
		goto dead;
	seq = mas->seq;

	if (last < mas->min)
		goto ascend;

	offset = 0;
	while (offset < end &&
	       mas_leaf_pivot(mas, node, type, offset) < last)
		offset++;

	for (;; offset--) {
		u8 m;

		if (offset < end)
			pivot = mas_leaf_pivot(mas, node, type, offset);
		else
			pivot = mas->max;

		if (pivot < min) {
			if (unlikely(offset >= end))
				goto dead;
			low = pivot + 1;
			offset++;
			goto underflow;
		}

		m = READ_ONCE(marks[offset]);
		if (m & BIT(mark)) {
			low = mas_leaf_min(mas, node, type, offset);
			entry = mas_slot(mas, slots, offset);
			if (unlikely(ma_dead_node(node)))
				goto dead;

			if (ma_is_leaf(type)) {
				if (ma_leaf_seq_changed(node, type, seq))
					goto collide;
				if (likely(entry)) {
					mas->offset = offset;
					mas->index = low;
					mas->last = pivot;
					mas->end = end;
					mas->seq = seq;
					return entry;
				}
			} else {
				mas->node = entry;
				mas->min = low;
				mas->max = pivot;
				goto retry;
			}
		}

		if (!offset)
			break;
	}

ascend:
	if (mas->min <= min || mte_is_root(mas->node)) {
		low = mas->min;
		offset = 0;
		goto underflow;
	}

	if (unlikely(ma_dead_node(node)))
		goto dead;
	if (ma_leaf_seq_changed(node, type, seq))
		goto collide;

	last = mas->min - 1;
	if (unlikely(mas_ascend(mas)))
		goto dead;
	goto retry;

underflow:
	if (ma_is_leaf(type)) {
		pivot = offset < end ? mas_leaf_pivot(mas, node, type, offset) :
				       mas->max;
	} else {
		low = max_t(u64, min, low);
		pivot = low;
	}
	if (unlikely(ma_dead_node(node)))
		goto dead;
	if (ma_leaf_seq_changed(node, type, seq))
		goto collide;

	if (ma_is_leaf(type)) {
		mas->offset = offset;
		mas->end = end;
		mas->seq = seq;
	}
	mas->index = low;
	mas->last = pivot;
	mas->status = ma_underflow;
	return NULL;

dead:
	mas_rewalk(mas, last);
	if (likely(mas_is_active(mas)))
		goto retry;

	if (mas_prev_rewalk_ceiling(mas, min, &entry)) {
		if (mas_is_active(mas)) {
			last = min(last, mas_tree_max(mas));
			goto retry;
		}
		if (mas_is_underflow(mas))
			return NULL;
	}

	if (mas_is_none(mas)) {
		mas->index = 0;
		mas->last = mas_none_last(last);
		return NULL;
	}

	mas->status = ma_underflow;
	return NULL;

collide:
	ma_seq_collide(node, type);
	goto retry;
}

/**
 * mas_find_marked() - On the first call, find the entry with @mark at or after
 * mas->index up to %max.  Otherwise, find the next one.
 * @mas: The maple state
 * @max: The maximum value to check.
 * @mark: The mark
 *
 * Must hold rcu_read_lock or the write lock.  Under RCU, concurrent stores or
 * mark updates may cause a marked entry to be missed; hold the lock if strict
 * mark consistency is required.
 * If an entry exists, last and index are updated accordingly.
 * May set @mas->status to ma_overflow.
 *
 * Return: The entry or %NULL.
 */
void *mas_find_marked(struct ma_state *mas, u64 max, mt_mark_t mark)
{
	void *entry;
	u64 start;

	if (mark > MT_MARK_MAX || !mt_has_marks(mas->tree))
		return NULL;

	mas_may_init_lock_check(mas);
	if (mas->status == ma_pause) {
		if (unlikely(mas->last >= max))
			return NULL;
		mas->index = ++mas->last;
		mas->status = ma_start;
	}
	if (mas_is_start(mas)) {
		if (unlikely(mas->index > max))
			return NULL;
		mas_start(mas);
		if (likely(mas_is_active(mas))) {
			if (unlikely(mas_above_ceiling(mas, mas->index))) {
				mas->status = ma_overflow;
				mas->index = mas->max + 1;
				mas->last = U64_MAX;
				return NULL;
			}
			return mas_next_marked(mas, mas->index, max, mark);
		}
		if (mas_is_none(mas)) {
			mas->last = mas_none_last(mas->index);
			mas->index = mas->min;
		}
		return NULL;
	}

	start = (mas->status == ma_none) ? mas->last : mas->index;

retry:
	entry = NULL;
	if (mas_find_setup(mas, max, &entry)) {
		int ret;

		if (!entry)
			return NULL;

		ret = mas_active_mark(mas, start, entry, mark);
		if (unlikely(ret == -EAGAIN)) {
			mas->index = start;
			mas->last = start;
			mas->status = ma_start;
			goto retry;
		}
		if (ret > 0)
			return entry;
	}

	if (mas->last >= max) {
		mas->status = ma_overflow;
		return NULL;
	}

	entry = mas_next_marked(mas, mas->last + 1, max, mark);
	if (entry)
		mas->status = ma_active;

	return entry;
}
EXPORT_SYMBOL_GPL(mas_find_marked);

/**
 * mas_find_marked_rev() - On the first call, find the entry with @mark at or
 * below mas->index down to %min.  Otherwise, find the previous one.
 * @mas: The maple state
 * @min: The minimum value to check.
 * @mark: The mark
 *
 * Must hold rcu_read_lock or the write lock.  Under RCU, concurrent stores or
 * mark updates may cause a marked entry to be missed; hold the lock if strict
 * mark consistency is required.
 * If an entry exists, last and index are updated accordingly.
 * May set @mas->status to ma_underflow.
 *
 * Return: The entry or %NULL.
 */
void *mas_find_marked_rev(struct ma_state *mas, u64 min, mt_mark_t mark)
{
	void *entry;
	u64 start;

	if (mark > MT_MARK_MAX || !mt_has_marks(mas->tree))
		return NULL;

	mas_may_init_lock_check(mas);
	if (mas->status == ma_pause) {
		if (unlikely(mas->index <= min)) {
			mas->status = ma_underflow;
			return NULL;
		}
		mas->last = --mas->index;
		mas->status = ma_start;
	}
	if (mas_is_start(mas)) {
		if (unlikely(mas->index < min))
			return NULL;
		mas_start(mas);
		if (likely(mas_is_active(mas))) {
			if (unlikely(mas_above_ceiling(mas, min))) {
				mas->status = ma_underflow;
				return NULL;
			}
			return mas_prev_marked(mas, min(mas->index, mas->max),
					       min, mark);
		}
		if (mas_is_none(mas)) {
			mas->last = mas_none_last(mas->index);
			mas->index = mas->min;
		}
		return NULL;
	}

	start = (mas->status == ma_overflow) ? mas->last : mas->index;

retry:
	entry = NULL;
	if (mas_find_rev_setup(mas, min, &entry)) {
		int ret;

		if (!entry)
			return NULL;

		ret = mas_active_mark(mas, start, entry, mark);
		if (unlikely(ret == -EAGAIN)) {
			mas->index = start;
			mas->last = start;
			mas->status = ma_start;
			goto retry;
		}
		if (ret > 0)
			return entry;
	}

	if (mas->index <= min) {
		mas->status = ma_underflow;
		return NULL;
	}

	entry = mas_prev_marked(mas, mas->index - 1, min, mark);
	if (entry)
		mas->status = ma_active;

	return entry;
}
EXPORT_SYMBOL_GPL(mas_find_marked_rev);

/* mas_rewind_node() - Step @mas to previous sibling node; false at start. */
static inline bool mas_rewind_node(struct ma_state *mas)
{
	unsigned char slot;

	if (mas_is_err(mas))
		return false;

	do {
		if (mte_is_root(mas->node)) {
			slot = mas->offset;
			if (!slot) {
				mas_set_err(mas, -EBUSY);
				return false;
			}
		} else {
			mas_ascend(mas);
			slot = mas->offset;
		}
	} while (!slot);

	mas->offset = --slot;
	return true;
}

/*
 * mas_rev_awalk() - Reverse allocation walk.  Search from high address to low,
 * for a gap of @size between @mas->index and @mas->last.
 * @mas: The maple state
 * @size: The size of the gap required
 */
static inline void mas_rev_awalk(struct ma_state *mas, u64 size)
{
	do {
		if (mas_rev_anode_descend(mas, size))
			return;

		mas_rewind_node(mas);
	} while (!mas_is_err(mas));
}

/* mas_skip_node() - Step @mas to the next sibling node; false at end. */
static inline bool mas_skip_node(struct ma_state *mas)
{
	if (mas_is_err(mas))
		return false;

	do {
		if (mte_is_root(mas->node)) {
			if (mas->offset >= mas_data_end(mas)) {
				mas_set_err(mas, -EBUSY);
				return false;
			}
		} else {
			mas_ascend(mas);
		}
	} while (mas->offset >= mas_data_end(mas));

	mas->offset++;
	return true;
}

/*
 * mas_awalk() - Allocation walk.  Search from low address to high, for a gap of
 * @size
 * @mas: The maple state
 * @size: The size of the gap required
 *
 * Search between @mas->index and @mas->last for a gap of @size.
 */
static inline void mas_awalk(struct ma_state *mas, u64 size)
{
	do {
		if (mas_anode_descend(mas, size))
			return;

		mas_skip_node(mas);
	} while (!mas_is_err(mas));
}

/*
 * mas_sparse_area() - Return upper or lower limit when searching for a gap in
 * an empty tree.
 * @mas: The maple state
 * @min: the minimum range
 * @max: The maximum range
 * @size: The size of the gap
 * @fwd: Searching forward or back
 */
static inline int mas_sparse_area(struct ma_state *mas, u64 min, u64 max,
				  u64 size, bool fwd)
{
	if (!unlikely(mas_is_none(mas)) && min == 0) {
		min++;
		/*
		 * At this time, min is increased, we need to recheck whether
		 * the size is satisfied.
		 */
		if (min > max || max - min + 1 < size)
			return -EBUSY;
	}
	/* mas_is_ptr */

	if (fwd) {
		mas->index = min;
		mas->last = min + size - 1;
	} else {
		mas->last = max;
		mas->index = max - size + 1;
	}
	return 0;
}

/*
 * mas_empty_area_above() - Allocate a gap above the 32-bit ceiling, joining a
 * trailing NULL in the tree if present.  Resets @mas to ma_start.
 */
static noinline int mas_empty_area_above(struct ma_state *mas, u64 min, u64 max,
				u64 size, bool fwd)
{
	u64 lo = mas_tree_max(mas);

	mas_set(mas, lo);
	if (mas_walk(mas))
		lo++;
	else
		lo = mas->index;

	if (lo < min)
		lo = min;

	if (max < lo || max - lo < size - 1) {
		mas_set_err(mas, -EBUSY);
		return -EBUSY;
	}

	if (fwd) {
		mas->index = lo;
		mas->last = lo + size - 1;
	} else {
		mas->last = max;
		mas->index = max - size + 1;
	}
	mas_reset(mas);
	return 0;
}

static inline int mas_empty_area_check(struct ma_state *mas, u64 min, u64 max,
				       u64 size)
{
	if (min > max)
		return -EINVAL;

	if (size == 0 || max - min < size - 1)
		return -EINVAL;

	if (mas_is_err(mas))
		return xa_err(mas->node);

	return 0;
}

/*
 * mas_empty_area() - Get the lowest address within the range that is
 * sufficient for the size requested.
 * @mas: The maple state
 * @min: The lowest value of the range
 * @max: The highest value of the range
 * @size: The size needed
 */
int mas_empty_area(struct ma_state *mas, u64 min, u64 max, u64 size)
{
	unsigned char offset;
	enum maple_type mt;
	struct maple_node *node;
	u64 ceiling;
	int ret;

	ret = mas_empty_area_check(mas, min, max, size);
	if (ret)
		return ret;

	/* Continue from an active node covering @min, two slots back. */
	if (!mas_is_active(mas) || min < mas->min) {
		mas_reset(mas);
		mas_start_wr(mas);
	} else if (min < mas->index || mas->offset < 2 ||
		   unlikely(ma_is_dense(mas_node_type(mas, mas->node)))) {
		mas->offset = 0;
	} else {
		mas->offset -= 2;
	}

	/* Empty set */
	if (mas_is_none(mas) || mas_is_ptr(mas))
		return mas_sparse_area(mas, min, max, size, true);

	/* The tree holds the gaps up to its ceiling, the rest is free. */
	ceiling = mas_tree_max(mas);
	if (min > ceiling)
		return mas_empty_area_above(mas, min, max, size, true);

	/* The start of the window can only be within these values */
	mas->index = min;
	mas->last = max > ceiling ? ceiling : max;
	mas_awalk(mas, size);

	if (unlikely(mas_is_err(mas))) {
		if (max > ceiling)
			return mas_empty_area_above(mas, min, max, size, true);

		return xa_err(mas->node);
	}

	offset = mas->offset;
	node = mas_mn(mas);
	mt = mas_node_type(mas, mas->node);
	min = mas_leaf_min(mas, node, mt, offset);
	if (mas->index < min)
		mas->index = min;
	mas->last = mas->index + size - 1;
	return 0;
}
EXPORT_SYMBOL_GPL(mas_empty_area);

/*
 * mas_empty_area_rev() - Get the highest address within the range that is
 * sufficient for the size requested.
 * @mas: The maple state
 * @min: The lowest value of the range
 * @max: The highest value of the range
 * @size: The size needed
 */
int mas_empty_area_rev(struct ma_state *mas, u64 min, u64 max, u64 size)
{
	bool fresh;
	u64 ceiling, target;
	int ret;

	ret = mas_empty_area_check(mas, min, max, size);
	if (ret)
		return ret;

	fresh = !mas_is_active(mas);
	if (fresh) {
		mas_reset(mas);
		mas_start_wr(mas);
	}

	if (unlikely(mas_is_none(mas) || mas_is_ptr(mas)))
		return mas_sparse_area(mas, min, max, size, false);

	/* The highest gap is the free space above the ceiling, if any. */
	ceiling = mas_tree_max(mas);
	target = min_t(u64, max, ceiling);
	if (!fresh && target > mas->max) {
		mas_reset(mas);
		mas_start_wr(mas);
		fresh = true;
	}

	if (fresh || target > mas->last ||
	    unlikely(ma_is_dense(mas_node_type(mas, mas->node))))
		mas->offset = MAPLE_NODE_SLOTS;

	if (max > ceiling) {
		if (!mas_empty_area_above(mas, min, max, size, false))
			return 0;

		if (min > ceiling)
			return -EBUSY;

		mas_reset(mas);
		mas_start_wr(mas);
		mas->offset = MAPLE_NODE_SLOTS;
	}

	/* The start of the window can only be within these values. */
	mas->index = min;
	mas->last = target;
	mas_rev_awalk(mas, size);

	if (mas_is_err(mas))
		return xa_err(mas->node);

	mas->index = mas->last - size + 1;
	return 0;
}
EXPORT_SYMBOL_GPL(mas_empty_area_rev);

/*
 * mte_dead_leaves() - Mark all leaves of a node as dead, or untag for freeing.
 * @enode: the encoded node
 * @mt: the maple tree
 * @slots: Pointer to the slot array
 * @free: true if freeing immediately without RCU
 *
 * Must hold the write lock.
 *
 * Return: The number of leaves in @slots.
 */
static inline
unsigned char mte_dead_leaves(struct maple_enode *enode, struct maple_tree *mt,
			      void __rcu **slots, bool free)
{
	struct maple_node *node;
	enum maple_type type;
	void *entry;
	int offset;

	for (offset = 0; offset < mt_slot_count(mt, enode); offset++) {
		entry = mt_slot(mt, slots, offset);
		type = mt_node_type(mt, entry);
		node = mte_to_node(entry);
		/* Use both node and type to catch LE & BE metadata */
		if (!node || !type)
			break;

		if (free) {
			RCU_INIT_POINTER(slots[offset], node);
			continue;
		}

		mte_set_node_dead(entry);
		node->type = type;
		rcu_assign_pointer(slots[offset], node);
	}

	return offset;
}

/*
 * mte_dead_walk() - Walk down a dead tree to just before the leaves
 * @enode: The maple encoded node
 * @offset: The starting offset
 *
 * Note: This can only be used from the RCU callback context.
 *
 * Return: The slots array of the node above the leaves.
 */
static void __rcu **mte_dead_walk(struct maple_enode **enode, unsigned char offset)
{
	struct maple_node *node, *next;
	void __rcu **slots = NULL;

	next = mte_to_node(*enode);
	do {
		*enode = ma_enode_ptr(next);
		node = mte_to_node(*enode);
		slots = ma_slots(node, node->type);
		next = rcu_dereference_protected(slots[offset],
					lock_is_held(&rcu_callback_map));
		offset = 0;
	} while (!ma_is_leaf(next->type));

	return slots;
}

/**
 * mt_free_walk() - Walk & free a tree in the RCU callback context
 * @head: The RCU head that's within the node.
 *
 * Note: This can only be used from the RCU callback context.
 */
static void mt_free_walk(struct rcu_head *head)
{
	void __rcu **slots;
	struct maple_node *node, *start;
	struct maple_enode *enode;
	unsigned char offset;
	enum maple_type type;

	node = container_of(head, struct maple_node, rcu);

	if (ma_is_leaf(node->type))
		goto free_leaf;

	start = node;
	enode = mt_mk_node(node, node->type);
	slots = mte_dead_walk(&enode, 0);
	node = mte_to_node(enode);
	do {
		mt_free_bulk(node->slot_len, slots);
		offset = node->parent_slot + 1;
		enode = node->piv_parent;
		if (mte_to_node(enode) == node)
			goto free_leaf;

		type = mte_to_node(enode)->type;
		slots = ma_slots(mte_to_node(enode), type);
		if (offset < mte_to_node(enode)->slot_len)
			slots = mte_dead_walk(&enode, offset);
		node = mte_to_node(enode);
	} while ((node != start) || (node->slot_len < offset));

	slots = ma_slots(node, node->type);
	mt_free_bulk(node->slot_len, slots);

free_leaf:
	kfree(node);
}

static inline void __rcu **mte_destroy_descend(struct maple_enode **enode,
	struct maple_tree *mt, struct maple_enode *prev, unsigned char offset)
{
	struct maple_node *node;
	struct maple_enode *next = *enode;
	void __rcu **slots = NULL;
	enum maple_type type;
	unsigned char next_offset = 0;

	do {
		*enode = next;
		node = mte_to_node(*enode);
		type = mt_node_type(mt, *enode);
		slots = ma_slots(node, type);
		next = mt_slot_locked(mt, slots, next_offset);
		if (!mte_is_leaf(next) && mte_dead_node(next))
			next = mt_slot_locked(mt, slots, ++next_offset);

		mte_set_node_dead(*enode);
		node->type = type;
		node->piv_parent = prev;
		node->parent_slot = offset;
		offset = next_offset;
		next_offset = 0;
		prev = *enode;
	} while (!mte_is_leaf(next));

	return slots;
}

static void mt_destroy_walk(struct maple_enode *enode, struct maple_tree *mt,
			    bool free)
{
	void __rcu **slots;
	struct maple_node *node = mte_to_node(enode);
	struct maple_enode *start;
	unsigned char len;

	if (mte_is_leaf(enode)) {
		if (!free) {
			mte_set_node_dead(enode);
			node->type = mt_node_type(mt, enode);
		}
		goto free_leaf;
	}

	start = enode;
	slots = mte_destroy_descend(&enode, mt, start, 0);
	node = mte_to_node(enode); // Updated in the above call.
	do {
		enum maple_type type;
		unsigned char offset;
		struct maple_enode *parent, *tmp;

		len = mte_dead_leaves(enode, mt, slots, free);
		if (free)
			mt_free_bulk(len, slots);
		else
			node->slot_len = len;
		offset = node->parent_slot + 1;
		enode = node->piv_parent;
		if (mte_to_node(enode) == node)
			goto free_leaf;

		type = mt_node_type(mt, enode);
		slots = ma_slots(mte_to_node(enode), type);
		if (offset >= mt_slots[type])
			goto next;

		tmp = mt_slot_locked(mt, slots, offset);
		if (mt_node_type(mt, tmp) && mte_to_node(tmp)) {
			parent = enode;
			enode = tmp;
			slots = mte_destroy_descend(&enode, mt, parent, offset);
		}
next:
		node = mte_to_node(enode);
	} while (mte_to_node(start) != node);

	node = mte_to_node(enode);
	len = mte_dead_leaves(enode, mt, slots, free);
	if (free)
		mt_free_bulk(len, slots);
	else
		node->slot_len = len;

free_leaf:
	if (free)
		kfree(node);
}

/*
 * mte_destroy_walk() - Free a tree or sub-tree.
 * @enode: the encoded maple node (maple_enode) to start
 * @mt: the tree to free - needed for node types.
 *
 * Must hold the write lock.
 */
static inline void mte_destroy_walk(struct maple_enode *enode,
				    struct maple_tree *mt)
{
	struct maple_node *node = mte_to_node(enode);

	if (mt_in_rcu(mt)) {
		mt_destroy_walk(enode, mt, false);
		call_rcu(&node->rcu, mt_free_walk);
	} else {
		mt_destroy_walk(enode, mt, true);
	}
}
/* Interface */

/**
 * mas_store() - Store an @entry.
 * @mas: The maple state.
 * @entry: The entry to store.
 *
 * The @mas->index and @mas->last is used to set the range for the @entry.
 *
 * Return: the first entry between mas->index and mas->last or %NULL.
 */
void *mas_store(struct ma_state *mas, void *entry)
{
	u64 index = mas->index;
	u64 last = mas->last;
	MA_WR_STATE(wr_mas, mas, entry);

	mas_may_init_lock_check(mas);
	trace_ma_write(TP_FCT, mas, 0, entry);
#ifdef CONFIG_DEBUG_MAPLE_TREE
	if (MAS_WARN_ON(mas, mas->index > mas->last))
		pr_err("Error %llX > %llX " PTR_FMT "\n",
		       (unsigned long long)mas->index,
		       (unsigned long long)mas->last, entry);

	if (mas->index > mas->last) {
		mas_set_err(mas, -EINVAL);
		return NULL;
	}

#endif

	/*
	 * Storing is the same operation as insert with the added caveat that it
	 * can overwrite entries.  Although this seems simple enough, one may
	 * want to examine what happens if a single store operation was to
	 * overwrite multiple entries within a self-balancing B-Tree.
	 */
	mas_wr_prealloc_setup(&wr_mas);
	if (unlikely(mas_is_err(mas)))
		return NULL;

	mas->store_type = mas_wr_store_type(&wr_mas);
	if (mas->mas_flags & MA_STATE_PREALLOC) {
		mas_wr_store_entry(&wr_mas);
		MAS_WR_BUG_ON(&wr_mas, mas_is_err(mas));
		return wr_mas.content;
	}

	mas_prealloc_calc(&wr_mas, entry);
	if (!mas->node_request)
		goto store;

	mas_alloc_nodes(mas, GFP_NOWAIT);
	if (mas_is_err(mas)) {
		if (!entry)
			__mas_set_range(mas, index, last);
		return NULL;
	}

store:
	mas_wr_store_entry(&wr_mas);
	mas_destroy(mas);
	return wr_mas.content;
}
EXPORT_SYMBOL_GPL(mas_store);

/**
 * mas_replace_entry() - Replace an existing non-NULL entry in place.
 * @mas: The maple state, positioned at the entry to replace.
 * @entry: The new non-NULL entry to store.
 *
 * Replaces the non-NULL entry at @mas's current position without changing its
 * range, gaps, or marks.  The caller must hold the write lock and have @mas
 * positioned at the existing entry (e.g. from mas_find()).
 */
void mas_replace_entry(struct ma_state *mas, void *entry)
{
	void __rcu **slots;

	mas_lock_check(mas);
	trace_ma_write(TP_FCT, mas, 0, entry);
	if (unlikely(mas_is_ptr(mas))) {
#ifdef CONFIG_DEBUG_MAPLE_TREE
		MAS_WARN_ON(mas, !entry || (((unsigned long)entry & 3) == 2));
#endif
		rcu_assign_pointer(mas->tree->ma_root, entry);
		return;
	}

#ifdef CONFIG_DEBUG_MAPLE_TREE
	MAS_WARN_ON(mas, !entry || !mas_is_active(mas) ||
		    !mte_is_leaf(mas->node) || mas->offset > mas->end);
#endif
	slots = ma_slots(mas_mn(mas), mas_node_type(mas, mas->node));
#ifdef CONFIG_DEBUG_MAPLE_TREE
	MAS_WARN_ON(mas, !mas_slot_locked(mas, slots, mas->offset));
#endif
	rcu_assign_pointer(slots[mas->offset], entry);
}
EXPORT_SYMBOL_GPL(mas_replace_entry);

/**
 * mas_store_gfp() - Store a value into the tree.
 * @mas: The maple state
 * @entry: The entry to store
 * @gfp: The GFP_FLAGS to use for allocations if necessary.
 *
 * Return: 0 on success, -EINVAL on invalid request, -ENOMEM if memory could not
 * be allocated.
 */
int mas_store_gfp(struct ma_state *mas, void *entry, gfp_t gfp)
{
	MA_WR_STATE(wr_mas, mas, entry);
	int ret = 0;

	mas_may_init_lock_check(mas);
retry:
	mas_wr_preallocate(&wr_mas, entry);
	if (unlikely(mas_nomem(mas, gfp)))
		goto retry;

	if (mas_is_err(mas)) {
		ret = xa_err(mas->node);
		goto out;
	}

	mas_wr_store_entry(&wr_mas);
out:
	mas_destroy(mas);
	return ret;
}
EXPORT_SYMBOL_GPL(mas_store_gfp);

static noinline void mas_wr_store_fallback(struct ma_wr_state *wr_mas)
{
	mas_wr_store_entry(wr_mas);
}

static __always_inline void
ma_wr_slot_store_alloc_leaf(struct ma_wr_state *wr_mas, bool is32)
{
	struct ma_state *mas = wr_mas->mas;
	unsigned char offset = mas->offset;
	void __rcu **slots = wr_mas->slots;
	struct maple_metadata *meta = is32 ? &wr_mas->node->mr32.meta :
					     &wr_mas->node->mr64.meta;
	unsigned char dst = offset;
	bool gap = false;
	bool in_rcu = mt_in_rcu(mas->tree);
	bool expand = wr_mas->offset_end - offset != 1;
	struct ma_seq_guard g = { };
	u64 piv0, d0, d1 = 0;

	MAS_WR_BUG_ON(wr_mas,
		      in_rcu && !ma_wr_can_inplace_rcu_type(mas, wr_mas->type,
							    mas->end));

	gap |= !wr_mas->content;
	gap |= !mt_slot_locked(mas->tree, slots, offset + 1);
	if (unlikely(expand))
		gap |= !mt_slot_locked(mas->tree, slots, offset + 2);

	if (mas->index > wr_mas->r_min)
		dst++;
	piv0 = (!expand && dst == offset) ? mas->last : mas->index - 1;
	ma_warn_pivot(wr_mas->type, mas->min, piv0);
	d0 = piv0 - mas->min;
	if (unlikely(expand)) {
		ma_warn_pivot(wr_mas->type, mas->min, mas->last);
		d1 = mas->last - mas->min;
	}

	if (in_rcu)
		g = ma_seq_write_begin(meta, offset);

	rcu_assign_pointer(slots[dst], wr_mas->entry);
	if (is32) {
		WRITE_ONCE(wr_mas->pivots32[offset], (u32)d0);
		if (expand)
			WRITE_ONCE(wr_mas->pivots32[offset + 1], (u32)d1);
	} else {
		WRITE_ONCE(wr_mas->pivots[offset], d0);
		if (expand)
			WRITE_ONCE(wr_mas->pivots[offset + 1], d1);
	}

	mas->offset = dst;
	if (in_rcu)
		ma_seq_write_end(mas, g);

	trace_ma_write(TP_FCT, mas, 0, wr_mas->entry);
	if (unlikely(!wr_mas->entry || gap))
		mas_wr_update_parents_out(wr_mas, 0);
}

static __always_inline void
mas_store_prealloc_alloc_leaf(struct ma_wr_state *wr_mas, bool is32)
{
	struct ma_state *mas = wr_mas->mas;
	struct maple_node *node = mas_mn(mas);
	struct maple_metadata *meta = is32 ? &node->mr32.meta :
					     &node->mr64.meta;
	u64 rel = mas->index - mas->min;
	unsigned char offset = mas->offset;
	unsigned char count;

	BUILD_BUG_ON(offsetof(struct maple_range_32, pivot) !=
		     offsetof(struct maple_range_64, pivot));

	wr_mas->node = node;
	if (is32) {
		u32 *pivots = node->mr32.pivot;
		u32 span = mas->max - mas->min;

		wr_mas->type = maple_leaf_32;
		wr_mas->slots = node->mr32.slot;
		wr_mas->pivots32 = pivots;
		count = READ_ONCE(pivots[MAPLE_RANGE32_SLOTS - 2]) < span ?
			MAPLE_RANGE32_SLOTS - 1 : READ_ONCE(meta->end);
		while (offset < count && rel > pivots[offset])
			offset++;
		wr_mas->r_max = offset < count ?
				mas->min + pivots[offset] : mas->max;
		wr_mas->r_min = offset ?
				mas->min + pivots[offset - 1] + 1 : mas->min;
	} else {
		u64 *pivots = node->mr64.pivot;
		u64 span = mas->max - mas->min;

		wr_mas->type = maple_leaf_64;
		wr_mas->slots = node->mr64.slot;
		wr_mas->pivots = pivots;
		count = READ_ONCE(pivots[MAPLE_RANGE64_SLOTS - 2]) < span ?
			MAPLE_RANGE64_SLOTS - 1 : READ_ONCE(meta->end);
		while (offset < count && rel > pivots[offset])
			offset++;
		wr_mas->r_max = offset < count ?
				mas->min + pivots[offset] : mas->max;
		wr_mas->r_min = offset ?
				mas->min + pivots[offset - 1] + 1 : mas->min;
	}
	mas->end = count;
	mas->offset = offset;
	wr_mas->offset_end = offset;

	if (mas->store_type != wr_spanning_store) {
		wr_mas->content = mas_slot_locked(mas, wr_mas->slots, offset);
		if (likely(mas->last <= mas->max)) {
			if (likely(mas->last <= wr_mas->r_max)) {
				wr_mas->end_piv = wr_mas->r_max;
			} else {
				unsigned char eo = offset;
				u64 last_rel = mas->last - mas->min;

				if (is32) {
					u32 *piv = wr_mas->pivots32;

					while (eo < count && last_rel > piv[eo])
						eo++;
					wr_mas->end_piv = eo < count ?
						mas->min + piv[eo] : mas->max;
				} else {
					u64 *piv = wr_mas->pivots;

					while (eo < count && last_rel > piv[eo])
						eo++;
					wr_mas->end_piv = eo < count ?
						mas->min + piv[eo] : mas->max;
				}
				wr_mas->offset_end = eo;
			}
		}
	}

	trace_ma_write(TP_FCT, mas, 0, wr_mas->entry);
	if (likely(mas->store_type == wr_slot_store))
		ma_wr_slot_store_alloc_leaf(wr_mas, is32);
	else if (mas->store_type == wr_exact_fit)
		ma_wr_exact_fit(wr_mas, false, false, false);
	else
		mas_wr_store_fallback(wr_mas);
}

/**
 * mas_store_prealloc() - Store a value into the tree using memory
 * preallocated in the maple state.
 * @mas: The maple state
 * @entry: The entry to store.
 */
void mas_store_prealloc(struct ma_state *mas, void *entry)
{
	MA_WR_STATE(wr_mas, mas, entry);

	mas_lock_check(mas);
	if (mas->store_type == wr_store_root) {
		mas_wr_prealloc_setup(&wr_mas);
		goto store;
	}

	if (likely(mas->tree_type == MAPLE_TYPE_ALLOC)) {
		unsigned char base = mte_base_type(mas->node);

		if (base == maple_leaf_32 || base == maple_leaf_64) {
			mas_store_prealloc_alloc_leaf(&wr_mas,
						      base == maple_leaf_32);
			goto done;
		}
	}

	mas_wr_walk_descend(&wr_mas);
	if (mas->store_type != wr_spanning_store) {
		/* set wr_mas->content to current slot */
		wr_mas.content = mas_slot_locked(mas, wr_mas.slots, mas->offset);
		if (likely(mas->last <= mas->max))
			mas_wr_end_piv(&wr_mas);
	}

store:
	trace_ma_write(TP_FCT, mas, 0, entry);
	mas_wr_store_fallback(&wr_mas);
done:
	MAS_WR_BUG_ON(&wr_mas, mas_is_err(mas));
	mas_destroy(mas);
}
EXPORT_SYMBOL_GPL(mas_store_prealloc);

/**
 * mas_preallocate() - Preallocate enough nodes for a store operation
 * @mas: The maple state
 * @entry: The entry that will be stored
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * Return: 0 on success, -ENOMEM if memory could not be allocated.
 */
int mas_preallocate(struct ma_state *mas, void *entry, gfp_t gfp)
{
	u64 index = mas->index;
	u64 last = mas->last;
	MA_WR_STATE(wr_mas, mas, entry);

	mas_may_init_lock_check(mas);
	mas_wr_prealloc_setup(&wr_mas);
	if (unlikely(mas_is_err(mas)))
		return xa_err(mas->node);

	mas->mas_flags &= ~MA_STATE_PREALLOC;
	mas->store_type = mas_wr_store_type(&wr_mas);
	mas_prealloc_calc(&wr_mas, entry);
	if (!mas->node_request)
		goto set_flag;

	mas_alloc_nodes(mas, gfp);
	if (mas_is_err(mas)) {
		int ret = xa_err(mas->node);

		mas->node_request = 0;
		mas_destroy(mas);
		mas_reset(mas);
		if (!entry)
			__mas_set_range(mas, index, last);
		return ret;
	}

set_flag:
	mas->mas_flags |= MA_STATE_PREALLOC;
	return 0;
}
EXPORT_SYMBOL_GPL(mas_preallocate);

/*
 * mas_destroy() - destroy a maple state.
 * @mas: The maple state
 *
 * Upon completion, check the left-most node and rebalance against the node to
 * the right if necessary.  Frees any allocated nodes associated with this maple
 * state.
 */
void mas_destroy(struct ma_state *mas)
{
	mas->mas_flags &= ~MA_STATE_PREALLOC;
	mas_empty_nodes(mas);
}
EXPORT_SYMBOL_GPL(mas_destroy);

static void mas_may_activate(struct ma_state *mas)
{
	if (!mas->node || !mte_is_leaf(mas->node)) {
		mas->status = ma_start;
	} else if (mas->index > mas->max || mas->index < mas->min) {
		mas->status = ma_start;
	} else {
		mas->status = ma_active;
		mas_lock_check(mas);
	}
}

/* True on the tree's final range or above a born-32 ceiling. */
static inline bool mas_at_end(struct ma_state *mas)
{
	return mas->last >= mas_tree_max(mas);
}

/* mas_ceiling_overflow() - Overflow when walking past a born-32 ceiling. */
static inline bool mas_ceiling_overflow(struct ma_state *mas)
{
	if (!mas_is_none(mas) || !mas_above_ceiling(mas, mas->index))
		return false;

	mas->status = ma_overflow;
	mas->last = U64_MAX;
	return true;
}

static bool mas_next_setup(struct ma_state *mas, u64 max, void **entry)
{
	bool was_none = mas_is_none(mas);

	/* Callers must not pass an error state (mas_is_err()). */
	if (unlikely(mas->status != ma_underflow && mas->last >= max)) {
		mas->status = ma_overflow;
		return true;
	}

	switch (mas->status) {
	case ma_active:
		return false;
	case ma_none:
		fallthrough;
	case ma_pause:
		mas->status = ma_start;
		fallthrough;
	case ma_start:
		mas_walk(mas); /* Retries on dead nodes handled by mas_walk */
		break;
	case ma_overflow:
		if (mas_at_end(mas))
			return true;

		/* Overflowed before, but the max changed */
		mas_may_activate(mas);
		if (mas_is_start(mas))
			mas_walk(mas);
		break;
	case ma_underflow:
		/* The user expects the mas to be one before where it is */
		if (unlikely(mas->index > max)) {
			mas->status = ma_overflow;
			return true;
		}
		mas_may_activate(mas);
		*entry = mas_walk(mas);
		if (*entry)
			return true;
		if (unlikely(mas->last >= max)) {
			mas->status = ma_overflow;
			return true;
		}
		break;
	case ma_root:
		break;
	case ma_error:
		return true;
	}

	if (likely(mas_is_active(mas))) /* Fast path */
		return false;

	if (mas_is_ptr(mas)) {
		*entry = NULL;
		if (was_none && mas->index == 0) {
			mas->index = mas->last = 0;
			return true;
		}
		mas->index = 1;
		mas->last = mas_none_last(max);
		mas->status = ma_none;
		return true;
	}

	if (mas_is_none(mas)) {
		mas_ceiling_overflow(mas);
		return true;
	}

	return false;
}

/**
 * mas_next() - Get the next entry.
 * @mas: The maple state
 * @max: The maximum index to check.
 *
 * Returns the next entry after @mas->index.
 * Must hold rcu_read_lock or the write lock.
 * Can return the zero entry.
 * Must not be called when @mas is in an error state (mas_is_err()).
 *
 * Return: The next entry or %NULL
 */
void *mas_next(struct ma_state *mas, u64 max)
{
	void *entry = NULL;

	mas_may_init_lock_check(mas);
	if (unlikely(!mas_is_active(mas) || mas->last >= max)) {
		if (mas_next_setup(mas, max, &entry))
			return entry;
	}

	/* Retries on dead nodes handled by mas_next_slot */
	return mas_next_slot(mas, max, false);
}
EXPORT_SYMBOL_GPL(mas_next);

/**
 * mas_next_range() - Advance the maple state to the next range
 * @mas: The maple state
 * @max: The maximum index to check.
 *
 * Sets @mas->index and @mas->last to the range.
 * Must hold rcu_read_lock or the write lock.
 * Can return the zero entry.
 * Must not be called when @mas is in an error state (mas_is_err()).
 *
 * Return: The next entry or %NULL
 */
void *mas_next_range(struct ma_state *mas, u64 max)
{
	void *entry = NULL;

	mas_may_init_lock_check(mas);
	if (unlikely(!mas_is_active(mas) || mas->last >= max)) {
		if (mas_next_setup(mas, max, &entry))
			return entry;
	}

	/* Retries on dead nodes handled by mas_next_slot */
	return mas_next_slot(mas, max, true);
}
EXPORT_SYMBOL_GPL(mas_next_range);

/**
 * mt_next() - get the next value in the maple tree
 * @mt: The maple tree
 * @index: The start index
 * @max: The maximum index to check
 *
 * Takes RCU read lock internally to protect the search, which does not
 * protect the returned pointer after dropping RCU read lock.
 * See also: Documentation/core-api/maple_tree.rst
 *
 * Return: The entry higher than @index or %NULL if nothing is found.
 */
void *mt_next(struct maple_tree *mt, unsigned long index, unsigned long max)
{
	return mt_next_u64(mt, index, max);
}
EXPORT_SYMBOL_GPL(mt_next);

void *mt_next_u64(struct maple_tree *mt, u64 index, u64 max)
{
	void *entry = NULL;
	MA_STATE(mas, mt, index, index);

	rcu_read_lock();
	entry = mas_next(&mas, max);
	rcu_read_unlock();
	return entry;
}
EXPORT_SYMBOL_GPL(mt_next_u64);

/*
 * mas_prev_above_ceiling() - Step back onto U32_MAX when starting from the gap
 * above a born-32 tree.  Returns true if resolved.
 */
static inline bool mas_prev_above_ceiling(struct ma_state *mas, u64 min,
					  void **entry)
{
	u64 ceiling;

	if ((!mas_is_none(mas) && !mas_is_overflow(mas)) ||
	    !mas_above_ceiling(mas, mas->index))
		return false;

	ceiling = mas_tree_max(mas);
	if (ceiling < min) {
		mas->status = ma_underflow;
		*entry = NULL;
		return true;
	}

	mas->index = mas->last = ceiling;
	*entry = mas_walk(mas);
	return *entry != NULL;
}

static inline void mas_rev_root_ptr(struct ma_state *mas, u64 min,
				    void **entry)
{
	if (min) {
		mas->status = ma_underflow;
		*entry = NULL;
		return;
	}

	mas->index = mas->last = 0;
	mas->status = ma_start;
	*entry = mas_walk(mas);
	if (!*entry && mas_is_active(mas))
		mas->status = ma_underflow;
}

static bool mas_prev_setup(struct ma_state *mas, u64 min, void **entry)
{
	/* Callers must not pass an error state (mas_is_err()). */
	if (unlikely(mas->status != ma_overflow && mas->index <= min)) {
		mas->status = ma_underflow;
		return true;
	}

	switch (mas->status) {
	case ma_active:
		return false;
	case ma_start:
		break;
	case ma_none:
		fallthrough;
	case ma_pause:
		mas->status = ma_start;
		break;
	case ma_underflow:
		/* underflowed before but the min changed */
		mas_may_activate(mas);
		break;
	case ma_overflow:
		/* User expects mas to be one after where it is */
		if (unlikely(mas->last < min)) {
			mas->status = ma_underflow;
			return true;
		}
		if (mas_above_ceiling(mas, mas->index))
			break;
		mas_may_activate(mas);
		*entry = mas_walk(mas);
		if (*entry)
			return true;
		if (unlikely(mas->index <= min)) {
			mas->status = ma_underflow;
			return true;
		}
		break;
	case ma_root:
		break;
	case ma_error:
		return true;
	}

	if (mas_is_start(mas))
		mas_walk(mas);

	if (mas_prev_above_ceiling(mas, min, entry))
		return true;

	if (unlikely(mas_is_ptr(mas))) {
		if (!mas->index) {
			mas->status = ma_none;
			return true;
		}
		mas_rev_root_ptr(mas, min, entry);
		return true;
	}

	if (mas_is_none(mas)) {
		if (mas->index)
			mas_rev_root_ptr(mas, min, entry);
		return true;
	}

	return false;
}

/**
 * mas_prev() - Get the previous entry
 * @mas: The maple state
 * @min: The minimum value to check.
 *
 * Must hold rcu_read_lock or the write lock.
 * Will reset mas to ma_start if the status is ma_none.  Will stop on not
 * searchable nodes.
 * Must not be called when @mas is in an error state (mas_is_err()).
 *
 * Return: the previous value or %NULL.
 */
void *mas_prev(struct ma_state *mas, u64 min)
{
	void *entry = NULL;

	mas_may_init_lock_check(mas);
	if (unlikely(!mas_is_active(mas) || mas->index <= min)) {
		if (mas_prev_setup(mas, min, &entry))
			return entry;
	}

	return mas_prev_slot(mas, min, false);
}
EXPORT_SYMBOL_GPL(mas_prev);

/**
 * mas_prev_range() - Advance to the previous range
 * @mas: The maple state
 * @min: The minimum value to check.
 *
 * Sets @mas->index and @mas->last to the range.
 * Must hold rcu_read_lock or the write lock.
 * Will reset mas to ma_start if the node is ma_none.  Will stop on not
 * searchable nodes.
 * Must not be called when @mas is in an error state (mas_is_err()).
 *
 * Return: the previous value or %NULL.
 */
void *mas_prev_range(struct ma_state *mas, u64 min)
{
	void *entry = NULL;

	mas_may_init_lock_check(mas);
	if (unlikely(!mas_is_active(mas) || mas->index <= min)) {
		if (mas_prev_setup(mas, min, &entry))
			return entry;
	}

	return mas_prev_slot(mas, min, true);
}
EXPORT_SYMBOL_GPL(mas_prev_range);

/**
 * mt_prev() - get the previous value in the maple tree
 * @mt: The maple tree
 * @index: The start index
 * @min: The minimum index to check
 *
 * Takes RCU read lock internally to protect the search, which does not
 * protect the returned pointer after dropping RCU read lock.
 * See also: Documentation/core-api/maple_tree.rst
 *
 * Return: The entry before @index or %NULL if nothing is found.
 */
void *mt_prev(struct maple_tree *mt, unsigned long index, unsigned long min)
{
	return mt_prev_u64(mt, index, min);
}
EXPORT_SYMBOL_GPL(mt_prev);

void *mt_prev_u64(struct maple_tree *mt, u64 index, u64 min)
{
	void *entry = NULL;
	MA_STATE(mas, mt, index, index);

	rcu_read_lock();
	entry = mas_prev(&mas, min);
	rcu_read_unlock();
	return entry;
}
EXPORT_SYMBOL_GPL(mt_prev_u64);

/**
 * mas_pause() - Pause a mas_find/mas_for_each to drop the lock.
 * @mas: The maple state to pause
 *
 * Some users need to pause a walk and drop the lock they're holding in
 * order to yield to a higher priority thread or carry out an operation
 * on an entry.  Those users should call this function before they drop
 * the lock.  It resets the @mas to be suitable for the next iteration
 * of the loop after the user has reacquired the lock.  If most entries
 * found during a walk require you to call mas_pause(), the mt_for_each()
 * iterator may be more appropriate.
 *
 */
void mas_pause(struct ma_state *mas)
{
	mas_lock_check(mas);
	mas->status = ma_pause;
	mas->node = NULL;
}
EXPORT_SYMBOL_GPL(mas_pause);

/**
 * mas_find_setup() - Internal function to set up mas_find*().
 * @mas: The maple state
 * @max: The maximum index
 * @entry: Pointer to the entry
 *
 * Returns: True if entry is the answer, false otherwise.
 */
static __always_inline bool mas_find_setup(struct ma_state *mas, u64 max,
					   void **entry)
{
	switch (mas->status) {
	case ma_active:
		if (mas->last < max)
			return false;
		return true;
	case ma_start:
		break;
	case ma_pause:
		if (unlikely(mas->last >= max))
			return true;

		mas->index = ++mas->last;
		mas->status = ma_start;
		break;
	case ma_none:
		if (mas_ceiling_overflow(mas))
			return true;

		if (unlikely(mas->last >= max))
			return true;

		mas->index = mas->last;
		mas->status = ma_start;
		break;
	case ma_underflow:
		/* mas is pointing at entry before unable to go lower */
		if (unlikely(mas->index > max)) {
			mas->status = ma_overflow;
			return true;
		}

		mas_may_activate(mas);
		*entry = mas_walk(mas);
		if (*entry)
			return true;
		break;
	case ma_overflow:
		if (unlikely(mas->last >= max || mas_at_end(mas)))
			return true;

		mas_may_activate(mas);
		*entry = mas_walk(mas);
		if (*entry)
			return true;
		break;
	case ma_root:
		break;
	case ma_error:
		return true;
	}

	if (mas_is_start(mas)) {
		/* First run or continue */
		if (mas->index > max)
			return true;

		*entry = mas_walk(mas);
		if (*entry)
			return true;

	}

	if (unlikely(mas_is_ptr(mas)))
		goto ptr_out_of_range;

	if (unlikely(mas_is_none(mas))) {
		mas_ceiling_overflow(mas);
		return true;
	}

	if (mas->index == max)
		return true;

	return false;

ptr_out_of_range:
	mas->status = ma_none;
	mas->index = 1;
	mas->last = mas_none_last(max);
	return true;
}

static noinline void *mas_find_slowpath(struct ma_state *mas, u64 max,
					bool empty)
{
	void *entry = NULL;

	if (mas_find_setup(mas, max, &entry))
		return entry;

	/* Retries on dead nodes handled by mas_next_slot */
	entry = mas_next_slot(mas, max, empty);
	/* Ignore overflow on active nodes; preserve ceiling ma_overflow. */
	if (!empty && unlikely(mas_is_overflow(mas) && mas->node))
		mas->status = ma_active;

	return entry;
}

/**
 * mas_find() - On the first call, find the entry at or after mas->index up to
 * %max.  Otherwise, find the entry after mas->index.
 * @mas: The maple state
 * @max: The maximum value to check.
 *
 * Must hold rcu_read_lock or the write lock.
 * If an entry exists, last and index are updated accordingly.
 * May set @mas->status to ma_overflow.
 *
 * Return: The entry or %NULL.
 */
void *mas_find(struct ma_state *mas, u64 max)
{
	void *entry;

	mas_may_init_lock_check(mas);
	if (likely(mas_is_active(mas))) {
		if (unlikely(mas->last >= max))
			return NULL;
	} else if (likely(mas_is_start(mas))) {
		if (unlikely(mas->index > max))
			return NULL;
		entry = mas_walk(mas);
		if (entry)
			return entry;
		if (unlikely(!mas_is_active(mas))) {
			mas_ceiling_overflow(mas);
			return NULL;
		}
		if (unlikely(mas->index == max))
			return NULL;
	} else {
		return mas_find_slowpath(mas, max, false);
	}

	/* Retries on dead nodes handled by mas_next_slot */
	entry = mas_next_slot(mas, max, false);
	/* Ignore overflow on active nodes; preserve ceiling ma_overflow. */
	if (unlikely(mas_is_overflow(mas) && mas->node))
		mas->status = ma_active;

	return entry;
}
EXPORT_SYMBOL_GPL(mas_find);

/**
 * mas_find_range() - On the first call, find the entry at or after
 * mas->index up to %max.  Otherwise, advance to the next slot mas->index.
 * @mas: The maple state
 * @max: The maximum value to check.
 *
 * Must hold rcu_read_lock or the write lock.
 * If an entry exists, last and index are updated accordingly.
 * May set @mas->status to ma_overflow.
 *
 * Return: The entry or %NULL.
 */
void *mas_find_range(struct ma_state *mas, u64 max)
{
	void *entry;

	mas_may_init_lock_check(mas);
	if (likely(mas_is_active(mas))) {
		if (unlikely(mas->last >= max))
			return NULL;
	} else if (likely(mas_is_start(mas))) {
		if (unlikely(mas->index > max))
			return NULL;
		entry = mas_walk(mas);
		if (entry)
			return entry;
		if (unlikely(!mas_is_active(mas))) {
			mas_ceiling_overflow(mas);
			return NULL;
		}
		if (unlikely(mas->index == max))
			return NULL;
	} else {
		return mas_find_slowpath(mas, max, true);
	}

	/* Retries on dead nodes handled by mas_next_slot */
	return mas_next_slot(mas, max, true);
}
EXPORT_SYMBOL_GPL(mas_find_range);

/**
 * mas_find_rev_setup() - Internal function to set up mas_find_*_rev()
 * @mas: The maple state
 * @min: The minimum index
 * @entry: Pointer to the entry
 *
 * Returns: True if entry is the answer, false otherwise.
 */
static bool mas_find_rev_setup(struct ma_state *mas, u64 min, void **entry)
{
	switch (mas->status) {
	case ma_active:
		goto active;
	case ma_start:
		break;
	case ma_pause:
		if (unlikely(mas->index <= min)) {
			mas->status = ma_underflow;
			return true;
		}
		mas->last = --mas->index;
		mas->status = ma_start;
		break;
	case ma_none:
		if (mas->index <= min)
			goto none;

		mas->last = mas->index;
		mas->status = ma_start;
		break;
	case ma_overflow: /* user expects the mas to be one after where it is */
		if (unlikely(mas->last < min)) {
			mas->status = ma_underflow;
			return true;
		}

		/* The gap above a tree of 32b has no node: step back onto it. */
		if (mas_above_ceiling(mas, mas->index))
			break;

		mas_may_activate(mas);
		*entry = mas_walk(mas);
		if (*entry)
			return true;
		break;
	case ma_underflow: /* user expects the mas to be one before where it is */
		if (unlikely(mas->index <= min))
			return true;

		mas_may_activate(mas);
		if (mas_is_start(mas))
			mas_walk(mas);
		break;
	case ma_root:
		break;
	case ma_error:
		return true;
	}

	if (mas_is_start(mas)) {
		/* First run or continue */
		if (mas->index < min)
			return true;

		*entry = mas_walk(mas);
		if (*entry)
			return true;
	}

	if (mas_prev_above_ceiling(mas, min, entry))
		return true;

	if (unlikely(mas_is_ptr(mas)))
		goto none;

	if (unlikely(mas_is_none(mas))) {
		/*
		 * Walked past the scalar root entry: return it if 0 >= @min,
		 * otherwise underflow or stay ma_none if the tree is empty.
		 */
		if (mas->index) {
			mas_rev_root_ptr(mas, min, entry);
			return true;
		}

		goto none;
	}

active:
	if (mas->index < min)
		return true;

	return false;

none:
	mas->status = ma_none;
	return true;
}

/**
 * mas_find_rev: On the first call, find the first non-null entry at or below
 * mas->index down to %min.  Otherwise find the first non-null entry below
 * mas->index down to %min.
 * @mas: The maple state
 * @min: The minimum value to check.
 *
 * Must hold rcu_read_lock or the write lock.
 * If an entry exists, last and index are updated accordingly.
 * May set @mas->status to ma_underflow.
 *
 * Return: The entry or %NULL.
 */
void *mas_find_rev(struct ma_state *mas, u64 min)
{
	void *entry = NULL;

	mas_may_init_lock_check(mas);
	if (mas_find_rev_setup(mas, min, &entry))
		return entry;

	/* Retries on dead nodes handled by mas_prev_slot */
	return mas_prev_slot(mas, min, false);

}
EXPORT_SYMBOL_GPL(mas_find_rev);

/**
 * mas_find_range_rev: On the first call, find the first non-null entry at or
 * below mas->index down to %min.  Otherwise advance to the previous slot after
 * mas->index down to %min.
 * @mas: The maple state
 * @min: The minimum value to check.
 *
 * Must hold rcu_read_lock or the write lock.
 * If an entry exists, last and index are updated accordingly.
 * May set @mas->status to ma_underflow.
 *
 * Return: The entry or %NULL.
 */
void *mas_find_range_rev(struct ma_state *mas, u64 min)
{
	void *entry = NULL;

	mas_may_init_lock_check(mas);
	if (mas_find_rev_setup(mas, min, &entry))
		return entry;

	/* Retries on dead nodes handled by mas_prev_slot */
	return mas_prev_slot(mas, min, true);
}
EXPORT_SYMBOL_GPL(mas_find_range_rev);

/**
 * mas_erase() - Find the range in which index resides and erase the entire
 * range.
 * @mas: The maple state
 *
 * Must hold the write lock.
 * Searches for @mas->index, sets @mas->index and @mas->last to the range and
 * erases that range.
 *
 * Note that erase requires allocations and will use GFP_KERNEL | __GFP_NOFAIL
 * to do so if necessary.  If the allocation fails, the internal lock will be
 * dropped to retry.  An externally locked tree must be protected by a lock that
 * allows blocking for this API.
 *
 * Return: the entry that was erased or %NULL, @mas->index and @mas->last are updated.
 */
void *mas_erase(struct ma_state *mas)
{
	void *entry;
	u64 index = mas->index;
	MA_WR_STATE(wr_mas, mas, NULL);

	/*
	 * In low memory situations, the allocation is retried with the gfp flag
	 * GFP_KERNEL | __GFP_NOFAIL.  The internal spinlock is dropped in
	 * mas_nomem_nofail(), however the external lock is not dropped.
	 */
	if (mt_external_lock(mas->tree))
		might_alloc(GFP_KERNEL);

	mas_make_walkable(mas);
write_retry:
	entry = mas_state_wr_walk(mas);
	if (!entry)
		goto out;

	/* Must reset to ensure spanning writes of last slot are detected */
	mas_reset(mas);
	mas_wr_preallocate(&wr_mas, NULL);
	if (mas_nomem_nofail(mas, index, index))
		goto write_retry;

	mas_wr_store_entry(&wr_mas);
out:
	mas_destroy(mas);
	return entry;
}
EXPORT_SYMBOL_GPL(mas_erase);

/*
 * __mas_nomem() - Slow path for mas_nomem(): allocate nodes when @mas holds
 * -ENOMEM.
 */
bool __mas_nomem(struct ma_state *mas, gfp_t gfp)
	__must_hold(mas->tree->ma_lock)
{
	bool unlock;

	if (likely(mas->node != MA_ERROR(-ENOMEM)))
		return false;

	/* Allocations can fail, don't do this. */
	WARN_ON_ONCE(!gfpflags_allow_blocking(gfp) &&
		     mt_external_lock(mas->tree));

	unlock = gfpflags_allow_blocking(gfp) && !mt_external_lock(mas->tree);
	if (unlock)
		mtree_unlock(mas->tree);
	mas_alloc_nodes(mas, gfp);
	if (unlock)
		mtree_lock(mas->tree);

	/*
	 * Return false on zero forward progress.  Partial allocations are kept
	 * so the retry path will attempt to get the rest.  The failure should
	 * not happen as we try our best to reclaim.  The user would need an
	 * external lock with a non-blocking gfp in a low memory situation.
	 */
	if (mas->node_request || (!mas->sheaf && !mas->alloc))
		return false;

	mas_reset(mas);
	return true;
}

/**
 * mas_nomem_nofail() - Retry allocations with __GFP_NOFAIL, if the maple state
 * has stored the -ENOMEM error.
 * @mas: The maple state
 * @index: The start of the range for the @mas reset
 * @last: The end of the range for the @mas reset
 *
 * Return: false if @mas isn't in an -ENOMEM state.  True if the allocation
 * happens, the state is reset.  The internal lock will be dropped and external
 * locks must allow blocking.
 */
bool mas_nomem_nofail(struct ma_state *mas, u64 index,
		u64 last)
	__must_hold(mas->tree->ma_lock)
{
	bool unlock;
	gfp_t gfp;

	if (likely(mas->node != MA_ERROR(-ENOMEM)))
		return false;

	gfp = GFP_KERNEL | __GFP_NOFAIL;
	unlock = !mt_external_lock(mas->tree);
	if (unlock)
		mtree_unlock(mas->tree);
	mas_alloc_nodes(mas, gfp);
	if (unlock)
		mtree_lock(mas->tree);

	mas_set_range(mas, index, last);
	return true;
}

void __init maple_tree_init(void)
{
	struct kmem_cache_args args = {
		.align  = sizeof(struct maple_node),
		.sheaf_capacity = 32,
	};

	maple_node_cache = kmem_cache_create("maple_node",
			sizeof(struct maple_node), &args,
			SLAB_PANIC);
}

static noinline void mtree_load_trace(const char *fn, struct maple_tree *mt,
		u64 index)
{
	MA_STATE(mas, mt, index, index);

	trace_ma_read(fn, &mas);
}

static __always_inline void *__mtree_load(struct maple_tree *mt, u64 index)
{
	struct maple_enode *root;
	struct maple_node *node;
	unsigned char base, tree_type;
	void *entry;

	rcu_read_lock();
retry:
	root = rcu_dereference_check(mt->ma_root, mt_locked(mt));
	if (unlikely(!xa_is_node(root))) {
		entry = index ? NULL : root;
		goto unlock;
	}

	root = mte_safe_root(root);
	node = mte_to_node(root);
	base = mte_base_type(root);
	if (unlikely(ma_dead_node(node)))
		goto retry;

	if (unlikely(node_is_32b(base) && index > U32_MAX)) {
		entry = NULL;
		goto unlock;
	}

	tree_type = mt_tree_type(mt);
	if (likely(tree_type == MAPLE_TYPE_ALLOC))
		entry = ma_lookup_walk(mt, root, index, MAPLE_TYPE_ALLOC);
	else if (tree_type == MAPLE_TYPE_MARKS)
		entry = mt_lookup_walk_marks(mt, root, index);
	else
		entry = mt_lookup_walk(mt, root, index);

	if (unlikely(xa_is_retry(entry)))
		goto retry;

unlock:
	rcu_read_unlock();
	if (xa_is_zero(entry))
		return NULL;

	return entry;
}

/**
 * mtree_load() - Load a value stored in a maple tree
 * @mt: The maple tree
 * @index: The index to load
 *
 * Return: the entry or %NULL
 */
void *mtree_load(struct maple_tree *mt, unsigned long index)
{
	if (unlikely(trace_ma_read_enabled()))
		mtree_load_trace(TP_FCT, mt, index);
	return __mtree_load(mt, index);
}
EXPORT_SYMBOL(mtree_load);

bool mtree_get_mark(struct maple_tree *mt, unsigned long index, mt_mark_t mark)
{
	return mtree_get_mark_u64(mt, index, mark);
}
EXPORT_SYMBOL(mtree_get_mark);

bool mtree_get_mark_u64(struct maple_tree *mt, u64 index, mt_mark_t mark)
{
	MA_STATE(mas, mt, index, index);
	bool ret;

	rcu_read_lock();
	ret = mas_get_mark(&mas, mark);
	rcu_read_unlock();
	return ret;
}
EXPORT_SYMBOL(mtree_get_mark_u64);

int mtree_set_mark(struct maple_tree *mt, unsigned long index, mt_mark_t mark)
{
	return mtree_set_mark_u64(mt, index, mark);
}
EXPORT_SYMBOL(mtree_set_mark);

int mtree_set_mark_u64(struct maple_tree *mt, u64 index, mt_mark_t mark)
{
	MA_STATE(mas, mt, index, index);

	mtree_lock(mt);
	mas_set_mark(&mas, mark);
	mtree_unlock(mt);
	if (mas_is_err(&mas))
		return xa_err(mas.node);

	return 0;
}
EXPORT_SYMBOL(mtree_set_mark_u64);

int mtree_clear_mark(struct maple_tree *mt, unsigned long index,
		     mt_mark_t mark)
{
	return mtree_clear_mark_u64(mt, index, mark);
}
EXPORT_SYMBOL(mtree_clear_mark);

int mtree_clear_mark_u64(struct maple_tree *mt, u64 index, mt_mark_t mark)
{
	MA_STATE(mas, mt, index, index);

	mtree_lock(mt);
	mas_clear_mark(&mas, mark);
	mtree_unlock(mt);
	if (mas_is_err(&mas))
		return xa_err(mas.node);

	return 0;
}
EXPORT_SYMBOL(mtree_clear_mark_u64);

/**
 * mtree_store_range() - Store an entry at a given range.
 * @mt: The maple tree
 * @index: The start of the range
 * @last: The end of the range
 * @entry: The entry to store
 * @gfp: The GFP_FLAGS to use for allocations
 *
 * Return: 0 on success, -EINVAL on invalid request, -ENOMEM if memory could not
 * be allocated.
 */
int mtree_store_range(struct maple_tree *mt, unsigned long index,
		unsigned long last, void *entry, gfp_t gfp)
{
	return mtree_store_range_u64(mt, index, last, entry, gfp);
}
EXPORT_SYMBOL(mtree_store_range);

/**
 * mtree_store() - Store an entry at a given index.
 * @mt: The maple tree
 * @index: The index to store the value
 * @entry: The entry to store
 * @gfp: The GFP_FLAGS to use for allocations
 *
 * Return: 0 on success, -EINVAL on invalid request, -ENOMEM if memory could not
 * be allocated.
 */
int mtree_store(struct maple_tree *mt, unsigned long index, void *entry,
		 gfp_t gfp)
{
	return mtree_store_range(mt, index, index, entry, gfp);
}
EXPORT_SYMBOL(mtree_store);

/**
 * mtree_insert_range() - Insert an entry from [first, last] at a given range
 *                        if there is no value.
 * @mt: The maple tree
 * @first: The start of the range
 * @last: The end of the range (inclusive)
 * @entry: The entry to store
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * Note that @last is inclusive. That is, @last = @first + length - 1;
 *
 * Return: 0 on success, -EEXISTS if the range is occupied, -EINVAL on invalid
 * request, -ENOMEM if memory could not be allocated.
 */
int mtree_insert_range(struct maple_tree *mt, unsigned long first,
		unsigned long last, void *entry, gfp_t gfp)
{
	return mtree_insert_range_u64(mt, first, last, entry, gfp);
}
EXPORT_SYMBOL(mtree_insert_range);

/**
 * mtree_insert() - Insert an entry at a given index if there is no value.
 * @mt: The maple tree
 * @index : The index to store the value
 * @entry: The entry to store
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * Return: 0 on success, -EEXISTS if the range is occupied, -EINVAL on invalid
 * request, -ENOMEM if memory could not be allocated.
 */
int mtree_insert(struct maple_tree *mt, unsigned long index, void *entry,
		 gfp_t gfp)
{
	return mtree_insert_range(mt, index, index, entry, gfp);
}
EXPORT_SYMBOL(mtree_insert);

int mtree_alloc_range(struct maple_tree *mt, unsigned long *startp,
		void *entry, unsigned long size, unsigned long min,
		unsigned long max, gfp_t gfp)
{
	u64 start;
	int ret;

	ret = mtree_alloc_range_u64(mt, &start, entry, size, min, max, gfp);
	if (!ret)
		*startp = (unsigned long)start;

	return ret;
}
EXPORT_SYMBOL(mtree_alloc_range);

int mtree_alloc_range_u64(struct maple_tree *mt, u64 *startp, void *entry,
		u64 size, u64 min, u64 max, gfp_t gfp)
{
	int ret = 0;

	MA_STATE(mas, mt, 0, 0);
	if (!mt_is_alloc(mt))
		return -EINVAL;

	if (WARN_ON_ONCE(mt_is_reserved(entry)))
		return -EINVAL;

	mtree_lock(mt);
retry:
	ret = mas_empty_area(&mas, min, max, size);
	if (ret)
		goto unlock;

	mas_insert(&mas, entry);
	/*
	 * mas_nomem() may release the lock, causing the allocated area
	 * to be unavailable, so try to allocate a free area again.
	 */
	if (mas_nomem(&mas, gfp))
		goto retry;

	if (mas_is_err(&mas))
		ret = xa_err(mas.node);
	else
		*startp = mas.index;

unlock:
	mtree_unlock(mt);
	mas_destroy(&mas);
	return ret;
}
EXPORT_SYMBOL(mtree_alloc_range_u64);

/**
 * mtree_alloc_cyclic() - Find somewhere to store this entry in the tree.
 * @mt: The maple tree.
 * @startp: Pointer to ID.
 * @range_lo: Lower bound of range to search.
 * @range_hi: Upper bound of range to search.
 * @entry: The entry to store.
 * @next: Pointer to next ID to allocate.
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * Finds an empty entry in @mt after @next, stores the new index into
 * the @id pointer, stores the entry at that index, then updates @next.
 *
 * Any tree will do: a single free index is found by the NULL bits alone.
 *
 * Context: Any context.  Takes and releases the mt.lock.  May sleep if
 * the @gfp flags permit.
 *
 * Return: 0 if the allocation succeeded without wrapping, 1 if the
 * allocation succeeded after wrapping, -ENOMEM if memory could not be
 * allocated, -EINVAL if @entry is reserved or the range is inverted, or
 * -EBUSY if there are no free entries.
 */
int mtree_alloc_cyclic(struct maple_tree *mt, unsigned long *startp,
		void *entry, unsigned long range_lo, unsigned long range_hi,
		unsigned long *next, gfp_t gfp)
{
	int ret;

	MA_STATE(mas, mt, 0, 0);

	if (WARN_ON_ONCE(mt_is_reserved(entry)))
		return -EINVAL;
	mtree_lock(mt);
	do {
		unsigned long lo = max(range_lo, *next);

		ret = mas_empty_area(&mas, lo, range_hi, 1);
		if (ret < 0 && lo > range_lo) {
			mas_reset(&mas);
			ret = mas_empty_area(&mas, range_lo, range_hi, 1);
			if (ret == 0)
				ret = 1;
		}
		if (ret < 0)
			goto out;

		mas_insert(&mas, entry);
	} while (mas_nomem(&mas, gfp));

	if (mas_is_err(&mas)) {
		ret = xa_err(mas.node);
		goto out;
	}

	if ((mt->ma_flags & MT_FLAGS_ALLOC_WRAPPED) && ret == 0) {
		mt->ma_flags &= ~MT_FLAGS_ALLOC_WRAPPED;
		ret = 1;
	}
	*startp = (unsigned long)mas.index;
	*next = *startp + 1;
	if (!*next)
		mt->ma_flags |= MT_FLAGS_ALLOC_WRAPPED;

out:
	mas_destroy(&mas);
	mtree_unlock(mt);
	return ret;
}
EXPORT_SYMBOL(mtree_alloc_cyclic);

int mtree_alloc_cyclic_u64(struct maple_tree *mt, u64 *startp, void *entry,
		u64 range_lo, u64 range_hi, u64 *next, gfp_t gfp)
{
	int ret;

	MA_STATE(mas, mt, 0, 0);

	if (WARN_ON_ONCE(mt_is_reserved(entry)))
		return -EINVAL;
	mtree_lock(mt);
	ret = mas_alloc_cyclic(&mas, startp, entry, range_lo, range_hi,
			       next, gfp);
	mtree_unlock(mt);
	return ret;
}
EXPORT_SYMBOL(mtree_alloc_cyclic_u64);

int mtree_alloc_rrange(struct maple_tree *mt, unsigned long *startp,
		void *entry, unsigned long size, unsigned long min,
		unsigned long max, gfp_t gfp)
{
	u64 start;
	int ret;

	ret = mtree_alloc_rrange_u64(mt, &start, entry, size, min, max, gfp);
	if (!ret)
		*startp = (unsigned long)start;

	return ret;
}
EXPORT_SYMBOL(mtree_alloc_rrange);

int mtree_alloc_rrange_u64(struct maple_tree *mt, u64 *startp, void *entry,
		u64 size, u64 min, u64 max, gfp_t gfp)
{
	int ret = 0;

	MA_STATE(mas, mt, 0, 0);
	if (!mt_is_alloc(mt))
		return -EINVAL;

	if (WARN_ON_ONCE(mt_is_reserved(entry)))
		return -EINVAL;

	mtree_lock(mt);
retry:
	ret = mas_empty_area_rev(&mas, min, max, size);
	if (ret)
		goto unlock;

	mas_insert(&mas, entry);
	/*
	 * mas_nomem() may release the lock, causing the allocated area
	 * to be unavailable, so try to allocate a free area again.
	 */
	if (mas_nomem(&mas, gfp))
		goto retry;

	if (mas_is_err(&mas))
		ret = xa_err(mas.node);
	else
		*startp = mas.index;

unlock:
	mtree_unlock(mt);
	mas_destroy(&mas);
	return ret;
}
EXPORT_SYMBOL(mtree_alloc_rrange_u64);

/**
 * mtree_erase() - Find an index and erase the entire range.
 * @mt: The maple tree
 * @index: The index to erase
 *
 * Erasing is the same as a walk to an entry then a store of a NULL to that
 * ENTIRE range.  In fact, it is implemented as such using the advanced API.
 *
 * Note that erase requires allocations and will use GFP_KERNEL | __GFP_NOFAIL
 * to do so if necessary.  If the allocation fails, the internal lock will be
 * dropped to retry.
 *
 * Return: The entry stored at the @index or %NULL
 */
void *mtree_erase(struct maple_tree *mt, unsigned long index)
{
	return mtree_erase_u64(mt, index);
}
EXPORT_SYMBOL(mtree_erase);

/*
 * u64-key variants: the real bodies.  The unsigned long calls above are thin
 * wrappers that promote the key; on 64-bit the widths match so it costs
 * nothing.
 */
void *mtree_load_u64(struct maple_tree *mt, u64 index)
{
	if (unlikely(trace_ma_read_enabled()))
		mtree_load_trace(TP_FCT, mt, index);
	return __mtree_load(mt, index);
}
EXPORT_SYMBOL(mtree_load_u64);

int mtree_store_range_u64(struct maple_tree *mt, u64 index, u64 last,
		void *entry, gfp_t gfp)
{
	MA_STATE(mas, mt, index, last);
	int ret = 0;

	trace_ma_write(TP_FCT, &mas, 0, entry);
	if (WARN_ON_ONCE(xa_is_advanced(entry)))
		return -EINVAL;

	if (index > last)
		return -EINVAL;

	mtree_lock(mt);
	ret = mas_store_gfp(&mas, entry, gfp);
	mtree_unlock(mt);

	return ret;
}
EXPORT_SYMBOL(mtree_store_range_u64);

int mtree_store_u64(struct maple_tree *mt, u64 index, void *entry, gfp_t gfp)
{
	return mtree_store_range_u64(mt, index, index, entry, gfp);
}
EXPORT_SYMBOL(mtree_store_u64);

int mtree_insert_range_u64(struct maple_tree *mt, u64 first, u64 last,
		void *entry, gfp_t gfp)
{
	MA_STATE(ms, mt, first, last);
	int ret = 0;

	if (WARN_ON_ONCE(xa_is_advanced(entry)))
		return -EINVAL;

	if (first > last)
		return -EINVAL;

	mtree_lock(mt);
retry:
	mas_insert(&ms, entry);
	if (mas_nomem(&ms, gfp))
		goto retry;

	mtree_unlock(mt);
	if (mas_is_err(&ms))
		ret = xa_err(ms.node);

	mas_destroy(&ms);
	return ret;
}
EXPORT_SYMBOL(mtree_insert_range_u64);

int mtree_insert_u64(struct maple_tree *mt, u64 index, void *entry, gfp_t gfp)
{
	return mtree_insert_range_u64(mt, index, index, entry, gfp);
}
EXPORT_SYMBOL(mtree_insert_u64);

void *mtree_erase_u64(struct maple_tree *mt, u64 index)
{
	void *entry = NULL;

	MA_STATE(mas, mt, index, index);
	trace_ma_op(TP_FCT, &mas);

	might_alloc(GFP_KERNEL);
	mtree_lock(mt);
	entry = mas_erase(&mas);
	mtree_unlock(mt);

	return entry;
}
EXPORT_SYMBOL(mtree_erase_u64);

/*
 * mas_dup_free() - Free an incomplete duplication of a tree.
 * @mas: The maple state of a incomplete tree.
 *
 * The parameter @mas->node passed in indicates that the allocation failed on
 * this node. This function frees all nodes starting from @mas->node in the
 * reverse order of mas_dup_build(). There is no need to hold the source tree
 * lock at this time.
 */
static void mas_dup_free(struct ma_state *mas)
{
	struct maple_node *node;
	enum maple_type type;
	void __rcu **slots;
	unsigned char count, i;

	/* Maybe the first node allocation failed. */
	if (mas_is_none(mas))
		return;

	while (!mte_is_root(mas->node)) {
		mas_ascend(mas);
		if (mas->offset) {
			mas->offset--;
			do {
				mas_descend(mas);
				mas->offset = mas_data_end(mas);
			} while (!mte_is_leaf(mas->node));

			mas_ascend(mas);
		}

		node = mte_to_node(mas->node);
		type = mas_node_type(mas, mas->node);
		slots = ma_slots(node, type);
		count = mas_data_end(mas) + 1;
		for (i = 0; i < count; i++)
			((unsigned long *)slots)[i] &= ~MAPLE_NODE_MASK;
		mt_free_bulk(count, slots);
	}

	node = mte_to_node(mas->node);
	kfree(node);
}

/*
 * mas_copy_node() - Copy a maple node and replace the parent.
 * @mas: The maple state of source tree.
 * @new_mas: The maple state of new tree.
 * @parent: The parent of the new node.
 *
 * Copy @mas->node to @new_mas->node, set @parent to be the parent of
 * @new_mas->node. If memory allocation fails, @mas is set to -ENOMEM.
 */
static inline void mas_copy_node(struct ma_state *mas, struct ma_state *new_mas,
		struct maple_pnode *parent)
{
	struct maple_node *node = mte_to_node(mas->node);
	struct maple_node *new_node = mte_to_node(new_mas->node);
	unsigned long val;

	/* Copy the node completely. */
	memcpy(new_node, node, sizeof(struct maple_node));
	/* Update the parent node pointer. */
	val = (unsigned long)node->parent & MAPLE_NODE_MASK;
	new_node->parent = ma_parent_ptr(val | (unsigned long)parent);
}

/*
 * mas_dup_alloc() - Allocate child nodes for a maple node, copying leaves.
 * @mas: The maple state of source tree.
 * @new_mas: The maple state of new tree.
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * This function allocates child nodes for @new_mas->node during the duplication
 * process, and copies them directly when they are leaves.  If memory allocation
 * fails, @mas is set to -ENOMEM.
 *
 * Return: true if the children were leaves (already copied), false otherwise.
 */
static inline bool mas_dup_alloc(struct ma_state *mas, struct ma_state *new_mas,
		gfp_t gfp)
{
	struct maple_node *node = mte_to_node(mas->node);
	struct maple_node *new_node = mte_to_node(new_mas->node);
	unsigned long pval = (unsigned long)ma_parent_ptr(new_node);
	struct maple_enode *enode;
	enum maple_type type;
	unsigned char count, i;
	void __rcu **slots;
	void __rcu **new_slots;
	unsigned long val;
	bool leaves;

	/* Allocate memory for child nodes. */
	type = mas_node_type(mas, mas->node);
	new_slots = ma_slots(new_node, type);
	count = mas->node_request = mas_data_end(mas) + 1;
	mas_alloc_nodes(mas, gfp);
	if (unlikely(mas_is_err(mas)))
		return false;

	slots = ma_slots(node, type);
	leaves = mte_is_leaf(mt_slot_locked(mas->tree, slots, 0));
	for (i = 0; i < count; i++) {
		struct maple_node *child = mas_pop_node(mas);

		enode = mt_slot_locked(mas->tree, slots, i);
		val = (unsigned long)enode & MAPLE_NODE_MASK;
		/*
		 * Warning, see rcu_assign_pointer() documentation.  Since this
		 * is a duplication of a tree, there are no readers walking the
		 * tree until after the rcu_assign_pointer() call in
		 * mas_dup_build().
		 */
		RCU_INIT_POINTER(new_slots[i],
				 ma_mnode_ptr((unsigned long)child | val));
		if (leaves) {
			struct maple_node *src = mte_to_node(enode);
			enum maple_type ctype = mas_node_type(mas, enode);
			unsigned long pbits;

			memcpy(child, src, sizeof(struct maple_node));
			pbits = (unsigned long)src->parent & MAPLE_NODE_MASK;
			child->parent = ma_parent_ptr(pbits | pval);
			ma_leaf_reset_seq(child, ctype);
		}
	}

	return leaves;
}

/*
 * mas_dup_build() - Build a new maple tree from a source tree
 * @mas: The maple state of source tree, need to be in MAS_START state.
 * @new_mas: The maple state of new tree, need to be in MAS_START state.
 * @gfp: The GFP_FLAGS to use for allocations.
 *
 * This function builds a new tree in DFS preorder. If the memory allocation
 * fails, the error code -ENOMEM will be set in @mas, and @new_mas points to the
 * last node. mas_dup_free() will free the incomplete duplication of a tree.
 *
 * Note that the attributes of the two trees need to be exactly the same, and the
 * new tree needs to be empty, otherwise -EINVAL will be set in @mas.
 */
static inline void mas_dup_build(struct ma_state *mas, struct ma_state *new_mas,
		gfp_t gfp)
{
	struct maple_node *node;
	struct maple_pnode *parent = NULL;
	struct maple_enode *root;
	enum maple_type type;

	if (unlikely(mt_attr(mas->tree) != mt_attr(new_mas->tree)) ||
	    unlikely(!mtree_empty(new_mas->tree))) {
		mas_set_err(mas, -EINVAL);
		return;
	}

	root = mas_start_wr(mas);
	if (mas_is_ptr(mas) || mas_is_none(mas))
		goto set_new_tree;

	node = mt_alloc_one(gfp);
	if (!node) {
		new_mas->status = ma_none;
		mas_set_err(mas, -ENOMEM);
		return;
	}

	type = mas_node_type(mas, mas->node);
	root = mt_mk_node(node, type);
	if (mte_has_null(mas->node))
		root = mte_set_null(root);
	new_mas->node = root;
	new_mas->tree_type = mas->tree_type;
	new_mas->root_64b = !node_is_32b(type);
	new_mas->min = 0;
	new_mas->max = mas_tree_max(new_mas);
	root = mte_mk_root(root);
	mas_copy_node(mas, new_mas, NULL);
	if (mte_is_leaf(mas->node)) {
		ma_leaf_reset_seq(node, type);
		goto done;
	}

	while (1) {
		if (!mas_dup_alloc(mas, new_mas, gfp)) {
			if (unlikely(mas_is_err(mas)))
				goto empty_mas;
		} else {
			/*
			 * This is the last leaf node and duplication is
			 * completed.
			 */
			if (mas->max == mas_tree_max(mas))
				goto done;

			do {
				mas_ascend(mas);
				mas_ascend(new_mas);
			} while (mas->offset == mas_data_end(mas));

			mas->offset++;
			new_mas->offset++;
		}

		mas_descend(mas);
		parent = ma_parent_ptr(mte_to_node(new_mas->node));
		mas_descend(new_mas);
		mas->offset = 0;
		new_mas->offset = 0;
		mas_copy_node(mas, new_mas, parent);
	}
done:
	/* Specially handle the parent of the root node. */
	mte_to_node(root)->parent = ma_parent_ptr(mas_tree_parent(new_mas));
set_new_tree:
	/* Make them the same height */
	new_mas->tree->ma_flags = mas->tree->ma_flags;
	rcu_assign_pointer(new_mas->tree->ma_root, root);
empty_mas:
	mas_empty_nodes(mas);
}

/**
 * __mt_dup(): Duplicate an entire maple tree
 * @mt: The source maple tree
 * @new: The new maple tree
 * @gfp: The GFP_FLAGS to use for allocations
 *
 * This function duplicates a maple tree in Depth-First Search (DFS) pre-order
 * traversal. It uses memcpy() to copy nodes in the source tree and allocate
 * new child nodes in non-leaf nodes. The new node is exactly the same as the
 * source node except for all the addresses stored in it. It will be faster than
 * traversing all elements in the source tree and inserting them one by one into
 * the new tree.
 * The user needs to ensure that the attributes of the source tree and the new
 * tree are the same, and the new tree needs to be an empty tree, otherwise
 * -EINVAL will be returned.
 * Note that the user needs to manually lock the source tree and the new tree.
 *
 * Return: 0 on success, -ENOMEM if memory could not be allocated, -EINVAL If
 * the attributes of the two trees are different or the new tree is not an empty
 * tree.
 */
int __mt_dup(struct maple_tree *mt, struct maple_tree *new, gfp_t gfp)
{
	int ret = 0;
	MA_STATE(mas, mt, 0, 0);
	MA_STATE(new_mas, new, 0, 0);

	mas_dup_build(&mas, &new_mas, gfp);
	if (unlikely(mas_is_err(&mas))) {
		ret = xa_err(mas.node);
		if (ret == -ENOMEM)
			mas_dup_free(&new_mas);
	}

	return ret;
}
EXPORT_SYMBOL(__mt_dup);

/**
 * mtree_dup(): Duplicate an entire maple tree
 * @mt: The source maple tree
 * @new: The new maple tree
 * @gfp: The GFP_FLAGS to use for allocations
 *
 * This function duplicates a maple tree in Depth-First Search (DFS) pre-order
 * traversal. It uses memcpy() to copy nodes in the source tree and allocate
 * new child nodes in non-leaf nodes. The new node is exactly the same as the
 * source node except for all the addresses stored in it. It will be faster than
 * traversing all elements in the source tree and inserting them one by one into
 * the new tree.
 * The user needs to ensure that the attributes of the source tree and the new
 * tree are the same, and the new tree needs to be an empty tree, otherwise
 * -EINVAL will be returned.
 * Note that this function acquires the internal spinlocks of both trees during
 * allocation, so @gfp must not allow blocking (e.g. %GFP_ATOMIC or %GFP_NOWAIT).
 * Callers that hold external sleeping locks should use __mt_dup() instead.
 *
 * Return: 0 on success, -ENOMEM if memory could not be allocated, -EINVAL If
 * the attributes of the two trees are different or the new tree is not an empty
 * tree.
 */
int mtree_dup(struct maple_tree *mt, struct maple_tree *new, gfp_t gfp)
{
	int ret = 0;
	MA_STATE(mas, mt, 0, 0);
	MA_STATE(new_mas, new, 0, 0);

	mas_lock(&new_mas);
	mas_lock_nested(&mas, SINGLE_DEPTH_NESTING);
	mas_dup_build(&mas, &new_mas, gfp);
	mas_unlock(&mas);
	if (unlikely(mas_is_err(&mas))) {
		ret = xa_err(mas.node);
		if (ret == -ENOMEM)
			mas_dup_free(&new_mas);
	}

	mas_unlock(&new_mas);
	return ret;
}
EXPORT_SYMBOL(mtree_dup);

/**
 * __mt_destroy() - Walk and free all nodes of a locked maple tree.
 * @mt: The maple tree
 *
 * Note: Does not handle locking.
 */
void __mt_destroy(struct maple_tree *mt)
{
	void *root = mt_root_locked(mt);

	rcu_assign_pointer(mt->ma_root, NULL);
	if (xa_is_node(root))
		mte_destroy_walk(root, mt);

	mt->ma_flags = mt_attr(mt);
}
EXPORT_SYMBOL_GPL(__mt_destroy);

/**
 * mtree_destroy() - Destroy a maple tree
 * @mt: The maple tree
 *
 * Frees all resources used by the tree.  Handles locking.
 */
void mtree_destroy(struct maple_tree *mt)
{
	mtree_lock(mt);
	__mt_destroy(mt);
	mtree_unlock(mt);
}
EXPORT_SYMBOL(mtree_destroy);

/* The caller's next index; a range ending past ULONG_MAX ends its walk. */
static inline unsigned long mt_find_index(u64 next)
{
#ifndef CONFIG_64BIT
	if (WARN_ON_ONCE(next - 1 > ULONG_MAX))
		return 0;
#endif
	return (unsigned long)next;
}

static __always_inline void *__mt_find(struct maple_tree *mt, u64 *index,
				       u64 max)
{
	MA_STATE(mas, mt, *index, *index);
	void *entry;
#ifdef CONFIG_DEBUG_MAPLE_TREE
	u64 copy = *index;
#endif

	trace_ma_read(TP_FCT, &mas);

	if ((*index) > max)
		return NULL;

	rcu_read_lock();
retry:
	entry = mas_state_walk(&mas);
	if (mas_is_start(&mas))
		goto retry;

	if (unlikely(xa_is_zero(entry)))
		entry = NULL;

	if (entry)
		goto unlock;

	while (mas_is_active(&mas) && (mas.last < max)) {
		entry = mas_next_slot(&mas, max, false);
		if (likely(entry && !xa_is_zero(entry)))
			break;
	}

	if (unlikely(xa_is_zero(entry)))
		entry = NULL;
unlock:
	rcu_read_unlock();
	if (likely(entry)) {
		*index = mas.last + 1;
#ifdef CONFIG_DEBUG_MAPLE_TREE
		if (MT_WARN_ON(mt, (*index) && ((*index) <= copy)))
			pr_err("index not increased! %llx <= %llx\n",
			       (unsigned long long)*index,
			       (unsigned long long)copy);
#endif
	}

	return entry;
}

/**
 * mt_find() - Search from the start up until an entry is found.
 * @mt: The maple tree
 * @index: Pointer which contains the start location of the search
 * @max: The maximum value of the search range
 *
 * Takes RCU read lock internally to protect the search, which does not
 * protect the returned pointer after dropping RCU read lock.
 * See also: Documentation/core-api/maple_tree.rst
 *
 * In case that an entry is found @index is updated to point to the next
 * possible entry independent whether the found entry is occupying a
 * single index or a range if indices.
 *
 * Return: The entry at or after the @index or %NULL
 */
void *mt_find(struct maple_tree *mt, unsigned long *index, unsigned long max)
{
	u64 idx = *index;
	void *entry;

	entry = __mt_find(mt, &idx, max);
	if (entry)
		*index = mt_find_index(idx);

	return entry;
}
EXPORT_SYMBOL(mt_find);

void *mt_find_u64(struct maple_tree *mt, u64 *index, u64 max)
{
	return __mt_find(mt, index, max);
}
EXPORT_SYMBOL(mt_find_u64);

bool mt_marked(struct maple_tree *mt, mt_mark_t mark)
{
	struct maple_enode *root;
	struct maple_node *node;
	enum maple_type type;
	bool has_seq;
	u16 seq = MA_SEQ_NONE;
	bool marked;

	if (mark > MT_MARK_MAX || !mt_has_marks(mt))
		return false;

	rcu_read_lock();
retry:
	root = rcu_dereference_check(mt->ma_root, mt_locked(mt));
	if (!xa_is_node(root)) {
		rcu_read_unlock();
		return false;
	}
	root = mte_safe_root(root);
	node = mte_to_node(root);
	type = mt_node_type(mt, root);
	has_seq = ma_is_leaf(type) && ma_leaf_has_seq(node, type);
	if (has_seq) {
		seq = READ_ONCE(ma_meta(node, type)->seq);
		if (unlikely(seq & 1)) {
			if (unlikely(ma_dead_node(node)))
				goto retry;
			cpu_relax();
			goto collide;
		}
		smp_rmb();
	}
	marked = !!(ma_marks_for_parent(node, type) & BIT(mark));
	if (unlikely(ma_dead_node(node)))
		goto retry;
	if (has_seq && unlikely(READ_ONCE(ma_meta(node, type)->seq) != seq))
		goto collide;
	rcu_read_unlock();
	return marked;

collide:
	ma_seq_collide(node, type);
	goto retry;
}
EXPORT_SYMBOL(mt_marked);

void *mt_find_marked(struct maple_tree *mt, unsigned long *index,
		     unsigned long max, mt_mark_t mark)
{
	u64 idx = *index;
	void *entry;

	entry = mt_find_marked_u64(mt, &idx, max, mark);
	if (entry)
		*index = mt_find_index(idx);

	return entry;
}
EXPORT_SYMBOL(mt_find_marked);

void *mt_find_marked_u64(struct maple_tree *mt, u64 *index, u64 max,
		mt_mark_t mark)
{
	MA_STATE(mas, mt, *index, *index);
	void *entry;
#ifdef CONFIG_DEBUG_MAPLE_TREE
	u64 copy = *index;
#endif

	if (mark == MT_PRESENT)
		return mt_find_u64(mt, index, max);

	if ((mark > MT_MARK_MAX) || ((*index) > max))
		return NULL;

	trace_ma_read(TP_FCT, &mas);
	rcu_read_lock();
	do {
		entry = mas_find_marked(&mas, max, mark);
	} while (entry && xa_is_zero(entry));
	rcu_read_unlock();

	if (likely(entry)) {
		*index = mas.last + 1;
#ifdef CONFIG_DEBUG_MAPLE_TREE
		if (MT_WARN_ON(mt, (*index) && ((*index) <= copy)))
			pr_err("index not increased! %llx <= %llx\n",
			       (unsigned long long)*index,
			       (unsigned long long)copy);
#endif
	}

	return entry;
}
EXPORT_SYMBOL(mt_find_marked_u64);

void *mt_find_after_marked(struct maple_tree *mt, unsigned long *index,
			   unsigned long max, mt_mark_t mark)
{
	if (!(*index))
		return NULL;

	return mt_find_marked(mt, index, max, mark);
}
EXPORT_SYMBOL(mt_find_after_marked);

void *mt_find_after_marked_u64(struct maple_tree *mt, u64 *index, u64 max,
		mt_mark_t mark)
{
	if (!(*index))
		return NULL;

	return mt_find_marked_u64(mt, index, max, mark);
}
EXPORT_SYMBOL(mt_find_after_marked_u64);

/**
 * mt_find_after() - Search from the start up until an entry is found.
 * @mt: The maple tree
 * @index: Pointer which contains the start location of the search
 * @max: The maximum value to check
 *
 * Same as mt_find() except that it checks @index for 0 before
 * searching. If @index == 0, the search is aborted. This covers a wrap
 * around of @index to 0 in an iterator loop.
 *
 * Return: The entry at or after the @index or %NULL
 */
void *mt_find_after(struct maple_tree *mt, unsigned long *index,
		    unsigned long max)
{
	if (!(*index))
		return NULL;

	return mt_find(mt, index, max);
}
EXPORT_SYMBOL(mt_find_after);

void *mt_find_after_u64(struct maple_tree *mt, u64 *index, u64 max)
{
	if (!(*index))
		return NULL;

	return mt_find_u64(mt, index, max);
}
EXPORT_SYMBOL(mt_find_after_u64);

#ifdef CONFIG_DEBUG_MAPLE_TREE
atomic_t maple_tree_tests_run;
EXPORT_SYMBOL_GPL(maple_tree_tests_run);
atomic_t maple_tree_tests_passed;
EXPORT_SYMBOL_GPL(maple_tree_tests_passed);

#ifndef __KERNEL__
extern void kmem_cache_set_non_kernel(struct kmem_cache *, unsigned int);
void mt_set_non_kernel(unsigned int val)
{
	kmem_cache_set_non_kernel(maple_node_cache, val);
}

extern void kmem_cache_set_callback(struct kmem_cache *cachep,
		void (*callback)(void *));
void mt_set_callback(void (*callback)(void *))
{
	kmem_cache_set_callback(maple_node_cache, callback);
}

extern void kmem_cache_set_private(struct kmem_cache *cachep, void *private);
void mt_set_private(void *private)
{
	kmem_cache_set_private(maple_node_cache, private);
}

extern unsigned long kmem_cache_get_alloc(struct kmem_cache *);
unsigned long mt_get_alloc_size(void)
{
	return kmem_cache_get_alloc(maple_node_cache);
}

extern void kmem_cache_zero_nr_tallocated(struct kmem_cache *);
void mt_zero_nr_tallocated(void)
{
	kmem_cache_zero_nr_tallocated(maple_node_cache);
}

extern unsigned int kmem_cache_nr_tallocated(struct kmem_cache *);
unsigned int mt_nr_tallocated(void)
{
	return kmem_cache_nr_tallocated(maple_node_cache);
}

extern unsigned int kmem_cache_nr_allocated(struct kmem_cache *);
unsigned int mt_nr_allocated(void)
{
	return kmem_cache_nr_allocated(maple_node_cache);
}

void mt_cache_shrink(void)
{
}
#else
/*
 * mt_cache_shrink() - For testing, don't use this.
 *
 * Certain testcases can trigger an OOM when combined with other memory
 * debugging configuration options.  This function is used to reduce the
 * possibility of an out of memory even due to kmem_cache objects remaining
 * around for longer than usual.
 */
void mt_cache_shrink(void)
{
	kmem_cache_shrink(maple_node_cache);

}
EXPORT_SYMBOL_GPL(mt_cache_shrink);

#endif /* not defined __KERNEL__ */
/*
 * mas_get_slot() - Get the entry in the maple state node stored at @offset.
 * @mas: The maple state
 * @offset: The offset into the slot array to fetch.
 *
 * Return: The entry stored at @offset.
 */
static inline struct maple_enode *mas_get_slot(struct ma_state *mas,
		unsigned char offset)
{
	return mas_slot(mas,
			ma_slots(mas_mn(mas), mas_node_type(mas, mas->node)),
			offset);
}

/* Depth first search, post-order */
static void mas_dfs_postorder(struct ma_state *mas, u64 max)
{

	struct maple_enode *p, *mn = mas->node;
	u64 p_min, p_max;
	u64 mn_min = mas->min, mn_max = mas->max;

	mas_next_node(mas, mas_mn(mas), max);
	if (!mas_is_overflow(mas))
		return;

	if (mte_is_root(mn))
		return;

	/* The overflow climbed; mas_ascend() needs the node's own range. */
	mas->node = mn;
	mas->min = mn_min;
	mas->max = mn_max;
	mas_ascend(mas);
	do {
		p = mas->node;
		p_min = mas->min;
		p_max = mas->max;
		mas_prev_node(mas, 0);
	} while (!mas_is_underflow(mas));

	mas->node = p;
	mas->max = p_max;
	mas->min = p_min;
}

/* Tree validations */
static void mt_dump_node(const struct maple_tree *mt, void *entry,
		u64 min, u64 max, unsigned int depth,
		enum mt_dump_format format);
static void mt_dump_range(u64 min, u64 max,
			  unsigned int depth, enum mt_dump_format format)
{
	static const char spaces[] = "                                ";

	switch (format) {
	case mt_dump_hex:
		if (min == max)
			pr_info("%.*s%llx: ", depth * 2, spaces,
				(unsigned long long)min);
		else
			pr_info("%.*s%llx-%llx: ", depth * 2, spaces,
				(unsigned long long)min,
				(unsigned long long)max);
		break;
	case mt_dump_dec:
		if (min == max)
			pr_info("%.*s%llu: ", depth * 2, spaces,
				(unsigned long long)min);
		else
			pr_info("%.*s%llu-%llu: ", depth * 2, spaces,
				(unsigned long long)min,
				(unsigned long long)max);
	}
}

static void mt_dump_entry(void *entry, u64 min, u64 max,
			  unsigned int depth, enum mt_dump_format format)
{
	mt_dump_range(min, max, depth, format);

	if (xa_is_value(entry))
		pr_cont("value %ld (0x%lx) [" PTR_FMT "]\n", xa_to_value(entry),
			xa_to_value(entry), entry);
	else if (xa_is_zero(entry))
		pr_cont("zero (%ld)\n", xa_to_internal(entry));
	else if (mt_is_reserved(entry))
		pr_cont("UNKNOWN ENTRY (" PTR_FMT ")\n", entry);
	else
		pr_cont(PTR_FMT "\n", entry);
}

static void mt_dump_marked_entry(void *entry, u64 min,
				 u64 max, unsigned int depth,
				 const char *marks,
				 enum mt_dump_format format)
{
	mt_dump_range(min, max, depth, format);
	pr_cont("%s ", marks);

	if (xa_is_value(entry))
		pr_cont("value %ld (0x%lx) [" PTR_FMT "]\n", xa_to_value(entry),
			xa_to_value(entry), entry);
	else if (xa_is_zero(entry))
		pr_cont("zero (%ld)\n", xa_to_internal(entry));
	else if (mt_is_reserved(entry))
		pr_cont("UNKNOWN ENTRY (" PTR_FMT ")\n", entry);
	else
		pr_cont(PTR_FMT "\n", entry);
}

static void mt_dump_range64(const struct maple_tree *mt, void *entry,
		u64 min, u64 max, unsigned int depth,
		enum mt_dump_format format)
{
	struct maple_range_64 *node = &mte_to_node(entry)->mr64;
	bool leaf = mte_is_leaf(entry);
	u64 first = min;
	int i;

	pr_cont(" contents: ");
	for (i = 0; i < MAPLE_RANGE64_SLOTS - 1; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont(PTR_FMT " %llX ", node->slot[i],
				(unsigned long long)node->pivot[i]);
			break;
		case mt_dump_dec:
			pr_cont(PTR_FMT " %llu ", node->slot[i],
				(unsigned long long)node->pivot[i]);
		}
	}
	pr_cont(PTR_FMT "\n", node->slot[i]);
	for (i = 0; i < MAPLE_RANGE64_SLOTS; i++) {
		u64 last = max;

		if (i < (MAPLE_RANGE64_SLOTS - 1)) {
			if (i > 0 && node->pivot[i] == U64_MAX &&
			    max - min < U64_MAX)
				break;
			last = min + node->pivot[i];
		}
		if (leaf)
			mt_dump_entry(mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);
		else if (node->slot[i])
			mt_dump_node(mt, mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);

		if (last == max)
			break;
		if (last > max) {
			switch (format) {
			case mt_dump_hex:
				pr_err("node " PTR_FMT " last (%llx) > max (%llx) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
				break;
			case mt_dump_dec:
				pr_err("node " PTR_FMT " last (%llu) > max (%llu) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
			}
		}
		first = last + 1;
	}
}

static void mt_dump_mrange64(const struct maple_tree *mt, void *entry,
		u64 min, u64 max, unsigned int depth,
		enum mt_dump_format format)
{
	struct maple_mrange_64 *node = &mte_to_node(entry)->mm64;
	enum maple_type type = mt_node_type(mt, entry);
	bool leaf = mte_is_leaf(entry);
	u64 first = min;
	char marks[12];
	int count[MAPLE_MARK_TYPES] = { 0 };
	int m;
	int i;

	pr_cont(" marks ");

	for (i = 0; i < MAPLE_MRANGE64_SLOTS; i++) {
		u64 last = max;

		if (i < (MAPLE_MRANGE64_SLOTS - 1)) {
			if (i > 0 && node->pivot[i] == U64_MAX &&
			    max - min < U64_MAX)
				break;
			last = min + node->pivot[i];
		}

		for (m = 0; m <= MT_MARK_MAX; m++) {
			if (ma_mark_test(node->mark, type, i, (mt_mark_t)m))
				count[m]++;
		}

		if (last == max)
			break;
	}

	pr_cont("[");
	for (m = 0; m <= MT_MARK_MAX; m++) {
		if (m == 4)
			pr_cont(" ");
		if (count[m] < 16)
			pr_cont("%x", count[m]);
		else
			pr_cont("+");
	}
	pr_cont("]");

	pr_cont(" contents: ");
	for (i = 0; i < MAPLE_MRANGE64_SLOTS - 1; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont(PTR_FMT " %llX ", node->slot[i],
				(unsigned long long)node->pivot[i]);
			break;
		case mt_dump_dec:
			pr_cont(PTR_FMT " %llu ", node->slot[i],
				(unsigned long long)node->pivot[i]);
		}
	}
	pr_cont(PTR_FMT "\n", node->slot[i]);
	for (i = 0; i < MAPLE_MRANGE64_SLOTS; i++) {
		u64 last = max;
		void *child;

		if (i < (MAPLE_MRANGE64_SLOTS - 1)) {
			if (i > 0 && node->pivot[i] == U64_MAX &&
			    max - min < U64_MAX)
				break;
			last = min + node->pivot[i];
		}

		child = mt_slot(mt, node->slot, i);
		marks[0] = '[';
		for (m = 0; m <= MT_MARK_MAX; m++)
			marks[1 + m + (m >= 4)] = ma_mark_test(node->mark, type, i, (mt_mark_t)m) ?
				'x' : '.';
		marks[5] = ' ';
		marks[10] = ']';
		marks[11] = '\0';

		if (leaf)
			if (!child)
				mt_dump_entry(child, first, last, depth + 1, format);
			else
				mt_dump_marked_entry(child, first, last, depth + 1,
						     marks, format);
		else if (child)
			mt_dump_node(mt, child,
					first, last, depth + 1, format);

		if (last == max)
			break;
		if (last > max) {
			switch (format) {
			case mt_dump_hex:
				pr_err("node " PTR_FMT " last (%llx) > max (%llx) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
				break;
			case mt_dump_dec:
				pr_err("node " PTR_FMT " last (%llu) > max (%llu) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
			}
		}
		first = last + 1;
	}
}

static void mt_dump_arange64(const struct maple_tree *mt, void *entry,
	u64 min, u64 max, unsigned int depth,
	enum mt_dump_format format)
{
	struct maple_arange_64 *node = &mte_to_node(entry)->ma64;
	u64 first = min;
	int i;

	pr_cont(" contents: ");
	for (i = 0; i < MAPLE_ARANGE64_SLOTS; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont("%llx ", (unsigned long long)node->gap[i]);
			break;
		case mt_dump_dec:
			pr_cont("%llu ", (unsigned long long)node->gap[i]);
		}
	}
	pr_cont("| %02X %02X| ", node->meta.end, node->meta.gap);
	for (i = 0; i < MAPLE_ARANGE64_SLOTS - 1; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont(PTR_FMT " %llX ", node->slot[i],
				(unsigned long long)node->pivot[i]);
			break;
		case mt_dump_dec:
			pr_cont(PTR_FMT " %llu ", node->slot[i],
				(unsigned long long)node->pivot[i]);
		}
	}
	pr_cont(PTR_FMT "\n", node->slot[i]);
	for (i = 0; i < MAPLE_ARANGE64_SLOTS; i++) {
		u64 last = max;

		if (i < (MAPLE_ARANGE64_SLOTS - 1)) {
			if (i > 0 && node->pivot[i] == U64_MAX &&
			    max - min < U64_MAX)
				break;
			last = min + node->pivot[i];
		} else if (!node->slot[i])
			break;
		if (node->slot[i])
			mt_dump_node(mt, mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);

		if (last == max)
			break;
		if (last > max) {
			switch (format) {
			case mt_dump_hex:
				pr_err("node " PTR_FMT " last (%llx) > max (%llx) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
				break;
			case mt_dump_dec:
				pr_err("node " PTR_FMT " last (%llu) > max (%llu) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
			}
		}
		first = last + 1;
	}
}

static void mt_dump_range32(const struct maple_tree *mt, void *entry,
		u64 min, u64 max, unsigned int depth,
		enum mt_dump_format format)
{
	struct maple_range_32 *node = &mte_to_node(entry)->mr32;
	bool leaf = mte_is_leaf(entry);
	u64 first = min;
	int i;

	pr_cont(" contents: ");
	for (i = 0; i < MAPLE_RANGE32_SLOTS - 1; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont(PTR_FMT " %X ", node->slot[i], node->pivot[i]);
			break;
		case mt_dump_dec:
			pr_cont(PTR_FMT " %u ", node->slot[i], node->pivot[i]);
		}
	}
	pr_cont(PTR_FMT "\n", node->slot[i]);
	for (i = 0; i < MAPLE_RANGE32_SLOTS; i++) {
		u64 last = max;

		if (i < (MAPLE_RANGE32_SLOTS - 1)) {
			last = min + node->pivot[i];
			if (i > 0 && node->pivot[i] == U32_MAX && last != max)
				break;
		}
		if (leaf)
			mt_dump_entry(mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);
		else if (node->slot[i])
			mt_dump_node(mt, mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);

		if (last == max)
			break;
		if (last > max) {
			switch (format) {
			case mt_dump_hex:
				pr_err("node " PTR_FMT " last (%llx) > max (%llx) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
				break;
			case mt_dump_dec:
				pr_err("node " PTR_FMT " last (%llu) > max (%llu) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
			}
		}
		first = last + 1;
	}
}

static void mt_dump_mrange32(const struct maple_tree *mt, void *entry,
		u64 min, u64 max, unsigned int depth,
		enum mt_dump_format format)
{
	struct maple_mrange_32 *node = &mte_to_node(entry)->mm32;
	enum maple_type type = mt_node_type(mt, entry);
	bool leaf = mte_is_leaf(entry);
	u64 first = min;
	int count[MAPLE_MARK_TYPES] = { 0 };
	int m;
	int i;

	pr_cont(" marks ");
	for (i = 0; i < MAPLE_MRANGE32_SLOTS; i++) {
		u64 last = max;

		if (i < (MAPLE_MRANGE32_SLOTS - 1)) {
			last = min + node->pivot[i];
			if (i > 0 && node->pivot[i] == U32_MAX && last != max)
				break;
		}

		for (m = 0; m <= MT_MARK_MAX; m++) {
			if (ma_mark_test(node->mark, type, i, (mt_mark_t)m))
				count[m]++;
		}

		if (last == max)
			break;
	}

	pr_cont("[");
	for (m = 0; m <= MT_MARK_MAX; m++) {
		if (m == 4)
			pr_cont(" ");
		if (count[m] < 16)
			pr_cont("%x", count[m]);
		else
			pr_cont("+");
	}
	pr_cont("]");

	pr_cont(" contents: ");
	for (i = 0; i < MAPLE_MRANGE32_SLOTS - 1; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont(PTR_FMT " %X ", node->slot[i], node->pivot[i]);
			break;
		case mt_dump_dec:
			pr_cont(PTR_FMT " %u ", node->slot[i], node->pivot[i]);
		}
	}
	pr_cont(PTR_FMT "\n", node->slot[i]);
	for (i = 0; i < MAPLE_MRANGE32_SLOTS; i++) {
		u64 last = max;
		char marks[12];

		if (i < (MAPLE_MRANGE32_SLOTS - 1)) {
			last = min + node->pivot[i];
			if (i > 0 && node->pivot[i] == U32_MAX && last != max)
				break;
		}

		marks[0] = '[';
		for (m = 0; m <= MT_MARK_MAX; m++)
			marks[1 + m + (m >= 4)] = ma_mark_test(node->mark, type, i, (mt_mark_t)m) ?
				'x' : '.';
		marks[5] = ' ';
		marks[10] = ']';
		marks[11] = '\0';

		if (leaf) {
			void *child = mt_slot(mt, node->slot, i);

			if (!child)
				mt_dump_entry(child, first, last, depth + 1, format);
			else
				mt_dump_marked_entry(child, first, last, depth + 1,
						     marks, format);
		} else if (node->slot[i])
			mt_dump_node(mt, mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);

		if (last == max)
			break;
		if (last > max) {
			switch (format) {
			case mt_dump_hex:
				pr_err("node " PTR_FMT " last (%llx) > max (%llx) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
				break;
			case mt_dump_dec:
				pr_err("node " PTR_FMT " last (%llu) > max (%llu) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
			}
		}
		first = last + 1;
	}
}

static void mt_dump_arange32(const struct maple_tree *mt, void *entry,
	u64 min, u64 max, unsigned int depth,
	enum mt_dump_format format)
{
	struct maple_arange_32 *node = &mte_to_node(entry)->ma32;
	u64 first = min;
	int i;

	pr_cont(" contents: ");
	for (i = 0; i < MAPLE_ARANGE32_SLOTS; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont("%X ", node->gap[i]);
			break;
		case mt_dump_dec:
			pr_cont("%u ", node->gap[i]);
		}
	}
	pr_cont("| %02X %02X| ", node->meta.end, node->meta.gap);
	for (i = 0; i < MAPLE_ARANGE32_SLOTS - 1; i++) {
		switch (format) {
		case mt_dump_hex:
			pr_cont(PTR_FMT " %X ", node->slot[i], node->pivot[i]);
			break;
		case mt_dump_dec:
			pr_cont(PTR_FMT " %u ", node->slot[i], node->pivot[i]);
		}
	}
	pr_cont(PTR_FMT "\n", node->slot[i]);
	for (i = 0; i < MAPLE_ARANGE32_SLOTS; i++) {
		u64 last = max;

		if (i < (MAPLE_ARANGE32_SLOTS - 1)) {
			last = min + node->pivot[i];
			if (i > 0 && node->pivot[i] == U32_MAX && last != max)
				break;
		} else if (!node->slot[i])
			break;
		if (node->slot[i])
			mt_dump_node(mt, mt_slot(mt, node->slot, i),
					first, last, depth + 1, format);

		if (last == max)
			break;
		if (last > max) {
			switch (format) {
			case mt_dump_hex:
				pr_err("node " PTR_FMT " last (%llx) > max (%llx) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
				break;
			case mt_dump_dec:
				pr_err("node " PTR_FMT " last (%llu) > max (%llu) at pivot %d!\n",
					node, (unsigned long long)last,
					(unsigned long long)max, i);
			}
		}
		first = last + 1;
	}
}

static void mt_dump_node(const struct maple_tree *mt, void *entry,
		u64 min, u64 max, unsigned int depth,
		enum mt_dump_format format)
{
	struct maple_node *node = mte_to_node(entry);
	unsigned int type = mt_node_type(mt, entry);
	unsigned int i;

	mt_dump_range(min, max, depth, format);

	pr_cont("node " PTR_FMT " depth %d type %d parent " PTR_FMT, node,
		depth, type, node ? node->parent : NULL);
	switch (type) {
	case maple_invalid:
		pr_cont(" INVALID TYPE\n");
		break;
	case maple_dense:
		pr_cont("\n");
		for (i = 0; i < mt_slots[type] && i <= max - min; i++)
			mt_dump_entry(mt_slot(mt, node->dense.slot, i),
					min + i, min + i, depth + 1, format);
		break;
	case maple_mdense:
		pr_cont("\n");
		for (i = 0; i < mt_slots[type] && i <= max - min; i++) {
			void *child = mt_slot(mt, node->mdense.slot, i);
			char marks[12];
			int m;

			if (!child) {
				mt_dump_entry(child, min + i, min + i,
					      depth + 1, format);
				continue;
			}

			marks[0] = '[';
			for (m = 0; m <= MT_MARK_MAX; m++)
				marks[1 + m + (m >= 4)] =
					ma_mark_test(node->mdense.mark, type, i,
						     (mt_mark_t)m) ? 'x' : '.';
			marks[5] = ' ';
			marks[10] = ']';
			marks[11] = '\0';
			mt_dump_marked_entry(child, min + i, min + i, depth + 1,
					     marks, format);
		}
		break;
	case maple_leaf_64:
	case maple_range_64:
		mt_dump_range64(mt, entry, min, max, depth, format);
		break;
	case maple_mleaf_64:
		mt_dump_mrange64(mt, entry, min, max, depth, format);
		break;
	case maple_arange_64:
		mt_dump_arange64(mt, entry, min, max, depth, format);
		break;
	case maple_mrange_64:
		mt_dump_mrange64(mt, entry, min, max, depth, format);
		break;
	case maple_leaf_32:
	case maple_range_32:
		mt_dump_range32(mt, entry, min, max, depth, format);
		break;
	case maple_mleaf_32:
		mt_dump_mrange32(mt, entry, min, max, depth, format);
		break;
	case maple_arange_32:
		mt_dump_arange32(mt, entry, min, max, depth, format);
		break;
	case maple_mrange_32:
		mt_dump_mrange32(mt, entry, min, max, depth, format);
		break;

	default:
		pr_cont(" UNKNOWN TYPE\n");
	}
}

void mt_dump(const struct maple_tree *mt, enum mt_dump_format format)
{
	void *entry = rcu_dereference_check(mt->ma_root, mt_locked(mt));

	pr_info("maple_tree(" PTR_FMT ") flags %X, height %u root " PTR_FMT "\n",
		 mt, mt->ma_flags, mt_height(mt), entry);
	if (xa_is_node(entry))
		mt_dump_node(mt, entry, 0, mt_node_max(mt, entry), 0, format);
	else if (entry)
		mt_dump_entry(entry, 0, 0, 0, format);
	else
		pr_info("(empty)\n");
}
EXPORT_SYMBOL_GPL(mt_dump);

/*
 * Calculate the maximum gap in a node and check if that's what is reported in
 * the parent (unless root).
 */
static void mas_validate_gaps(struct ma_state *mas)
{
	struct maple_enode *mte = mas->node;
	struct maple_node *p_mn, *node = mte_to_node(mte);
	enum maple_type mt = mas_node_type(mas, mas->node);
	u64 gap = 0, max_gap = 0;
	u64 p_end, p_start = mas->min;
	unsigned char p_slot, offset;
	bool has_gaps = false;
	unsigned int i;

	if (ma_is_dense(mt)) {
		for (i = 0; i <= mas->max - mas->min; i++) {
			if (mas_get_slot(mas, i)) {
				gap = 0;
				continue;
			}

			if (++gap > max_gap)
				max_gap = gap;
		}
		goto counted;
	}

	has_gaps = (mt == maple_arange_64 || mt == maple_arange_32);
	for (i = 0; i < mas_slot_count(mas, mte); i++) {
		p_end = mas_safe_pivot(mas, node, mt, i);

		if (!has_gaps) {
			if (!mas_get_slot(mas, i))
				gap = p_end - p_start + 1;
		} else {
			void *entry = mas_get_slot(mas, i);

			gap = ma_gap(node, mt, i);
			MT_BUG_ON(mas->tree, !entry);

			if (gap > p_end - p_start + 1) {
				pr_err(PTR_FMT "[%u] %llu >= %llu - %llu + 1 (%llu)\n",
				       mas_mn(mas), i, (unsigned long long)gap,
				       (unsigned long long)p_end,
				       (unsigned long long)p_start,
				       (unsigned long long)(p_end - p_start + 1));
				MT_BUG_ON(mas->tree, gap > p_end - p_start + 1);
			}
		}

		if (gap > max_gap)
			max_gap = gap;

		p_start = p_end + 1;
		if (p_end >= mas->max)
			break;
	}

counted:
	if (mt == maple_arange_64 || mt == maple_arange_32) {
		MT_BUG_ON(mas->tree, !has_gaps);
		offset = ma_meta_gap(node, mt);
		if (offset > i) {
			pr_err("gap offset " PTR_FMT "[%u] is invalid\n", node, offset);
			MT_BUG_ON(mas->tree, 1);
		}

		if (ma_gap(node, mt, offset) != max_gap) {
			pr_err("gap " PTR_FMT "[%u] is not the largest gap %llu\n",
			       node, offset, (unsigned long long)max_gap);
			MT_BUG_ON(mas->tree, 1);
		}

		for (i++ ; i < mas_slot_count(mas, mte); i++) {
			if (ma_gap(node, mt, i) != 0) {
				pr_err("gap " PTR_FMT "[%u] beyond node limit != 0\n",
				       node, i);
				MT_BUG_ON(mas->tree, 1);
			}
		}
	}

	if (mte_is_root(mte))
		return;

	p_slot = mte_parent_slot(mas->node);
	p_mn = mte_parent(mte);
	MT_BUG_ON(mas->tree, max_gap > mas->max);
	if (ma_gap(p_mn, mas_parent_type(mas, mte), p_slot) != max_gap) {
		pr_err("gap " PTR_FMT "[%u] != %llu\n", p_mn, p_slot,
		       (unsigned long long)max_gap);
		mt_dump(mas->tree, mt_dump_hex);
		MT_BUG_ON(mas->tree, 1);
	}
}

static void mas_validate_parent_slot(struct ma_state *mas)
{
	struct maple_node *parent;
	struct maple_enode *node;
	enum maple_type p_type;
	unsigned char p_slot;
	void __rcu **slots;
	int i;

	if (mte_is_root(mas->node))
		return;

	p_slot = mte_parent_slot(mas->node);
	p_type = mas_parent_type(mas, mas->node);
	parent = mte_parent(mas->node);
	slots = ma_slots(parent, p_type);
	MT_BUG_ON(mas->tree, mas_mn(mas) == parent);

	/* Check prev/next parent slot for duplicate node entry */

	for (i = 0; i < mt_slots[p_type]; i++) {
		node = mas_slot(mas, slots, i);
		if (i == p_slot) {
			if (mte_to_node(node) != mas_mn(mas))
				pr_err("parent " PTR_FMT "[%u] does not have " PTR_FMT "\n",
					parent, i, mas_mn(mas));
			MT_BUG_ON(mas->tree, mte_to_node(node) != mas_mn(mas));
		} else if (mte_to_node(node) == mas_mn(mas)) {
			pr_err("Invalid child " PTR_FMT " at parent " PTR_FMT "[%u] p_slot %u\n",
			       mas_mn(mas), parent, i, p_slot);
			MT_BUG_ON(mas->tree, 1);
		}
	}
}

static void mas_validate_null(struct ma_state *mas)
{
	enum maple_type type = mas_node_type(mas, mas->node);
	struct maple_node *node = mas_mn(mas);
	void __rcu **slots = ma_slots(node, type);
	unsigned char i, end;
	struct maple_enode *enode;
	bool has = false;

	if (ma_is_dense(type))
		end = mas->max - mas->min;
	else
		end = mas_data_end(mas);

	if (ma_is_leaf(type)) {
		for (i = 0; i <= end; i++) {
			if (!mas_slot(mas, slots, i)) {
				has = true;
				break;
			}
		}
	} else {
		for (i = 0; i <= end; i++) {
			if (mte_has_null(mas_slot(mas, slots, i))) {
				has = true;
				break;
			}
		}
	}
	if (mte_is_root(mas->node)) {
		enode = mas_root(mas);
	} else {
		enode = mas_slot(mas, ma_slots(mte_parent(mas->node),
					       mas_parent_type(mas, mas->node)),
				 mte_parent_slot(mas->node));
	}

	if (mte_has_null(enode) != has) {
		pr_err("NULL bit of " PTR_FMT " is %d, should be %d\n",
		       node, mte_has_null(enode), has);
		MT_BUG_ON(mas->tree, 1);
	}
}

static void mas_validate_child_slot(struct ma_state *mas)
{
	enum maple_type type = mas_node_type(mas, mas->node);
	void __rcu **slots = ma_slots(mte_to_node(mas->node), type);
	struct maple_enode *child;
	unsigned char i;

	if (mte_is_leaf(mas->node))
		return;

	for (i = 0; i < mt_slots[type]; i++) {
		child = mas_slot(mas, slots, i);

		if (!child) {
			pr_err("Non-leaf node lacks child at " PTR_FMT "[%u]\n",
			       mas_mn(mas), i);
			MT_BUG_ON(mas->tree, 1);
		}

		if (mte_parent_slot(child) != i) {
			pr_err("Slot error at " PTR_FMT "[%u]: child " PTR_FMT " has pslot %u\n",
			       mas_mn(mas), i, mte_to_node(child),
			       mte_parent_slot(child));
			MT_BUG_ON(mas->tree, 1);
		}

		if (mte_parent(child) != mte_to_node(mas->node)) {
			pr_err("child " PTR_FMT " has parent " PTR_FMT " not " PTR_FMT "\n",
			       mte_to_node(child), mte_parent(child),
			       mte_to_node(mas->node));
			MT_BUG_ON(mas->tree, 1);
		}

		if (i < mt_pivots[type] &&
		    ma_pivot(mte_to_node(mas->node), type, i, mas->min) ==
		    mas->max)
			break;
	}
}

/*
 * Validate all pivots are within mas->min and mas->max, check metadata ends
 * where the maximum ends and ensure there is no slots or pivots set outside of
 * the end of the data.  The pivots are deltas from mas->min, so a 32-bit node
 * must span no more than U32_MAX.
 */
static void mas_validate_limits(struct ma_state *mas)
{
	int i;
	u64 prev_piv = 0;
	enum maple_type type = mas_node_type(mas, mas->node);
	void __rcu **slots = ma_slots(mte_to_node(mas->node), type);

	if (node_is_32b(type) && mas->max - mas->min > U32_MAX) {
		pr_err(PTR_FMT " is 32-bit but spans %llx to %llx\n",
		       mas_mn(mas), (unsigned long long)mas->min,
		       (unsigned long long)mas->max);
		MAS_WARN_ON(mas, 1);
	}

	for (i = 0; i < mt_slots[type]; i++) {
		u64 piv;

		if (ma_is_dense(type))
			piv = mas->min + i;
		else
			piv = mas_safe_pivot(mas, mas_mn(mas), type, i);

		if (i && i < mt_pivots[type] && !ma_delta(mas_mn(mas), type, i)) {
			pr_err("Missing node limit pivot at " PTR_FMT "[%u]",
			       mas_mn(mas), i);
			MAS_WARN_ON(mas, 1);
		}

		if (prev_piv > piv) {
			pr_err(PTR_FMT "[%u] piv %llu < prev_piv %llu\n",
				mas_mn(mas), i, (unsigned long long)piv,
				(unsigned long long)prev_piv);
			MAS_WARN_ON(mas, piv < prev_piv);
		}

		if (piv < mas->min) {
			pr_err(PTR_FMT "[%u] %llu < %llu\n", mas_mn(mas), i,
				(unsigned long long)piv, (unsigned long long)mas->min);
			MAS_WARN_ON(mas, piv < mas->min);
		}
		if (piv > mas->max) {
			pr_err(PTR_FMT "[%u] %llu > %llu\n", mas_mn(mas), i,
				(unsigned long long)piv, (unsigned long long)mas->max);
			MAS_WARN_ON(mas, piv > mas->max);
		}
		prev_piv = piv;
		if (piv == mas->max)
			break;
	}

	if (mas_data_end(mas) != i) {
		pr_err("node" PTR_FMT ": data_end %u != the last slot offset %u\n",
		       mas_mn(mas), mas_data_end(mas), i);
		MT_BUG_ON(mas->tree, 1);
	}

	for (i += 1; i < mt_slots[type]; i++) {
		void *entry = mas_slot(mas, slots, i);

		if (entry && (i != mt_slots[type] - 1)) {
			pr_err(PTR_FMT "[%u] should not have entry " PTR_FMT "\n",
			       mas_mn(mas), i, entry);
			MT_BUG_ON(mas->tree, entry != NULL);
		}

		if (i < mt_pivots[type]) {
			u64 piv = ma_delta(mas_mn(mas), type, i);

			if (piv == (node_is_32b(type) ? U32_MAX : U64_MAX))
				continue;

			pr_err(PTR_FMT "[%u] should not have piv %llu\n",
			       mas_mn(mas), i, (unsigned long long)piv);
			MAS_WARN_ON(mas, i < mt_pivots[type] - 1);
		}
	}
}

static void mt_validate_nulls(struct maple_tree *mt)
{
	void *entry, *last = (void *)1;
	unsigned char offset = 0;
	void __rcu **slots;
	MA_STATE(mas, mt, 0, 0);

	mas_start(&mas);
	if (mas_is_none(&mas) || (mas_is_ptr(&mas)))
		return;

	while (!mte_is_leaf(mas.node))
		mas_descend(&mas);

	slots = ma_slots(mte_to_node(mas.node), mas_node_type(&mas, mas.node));
	do {
		entry = mas_slot(&mas, slots, offset);
		/* A dense leaf holds runs of NULLs, but not across its edges. */
		if (!last && !entry &&
		    !(offset && ma_is_dense(mas_node_type(&mas, mas.node)))) {
			pr_err("Sequential nulls end at " PTR_FMT "[%u]\n",
				mas_mn(&mas), offset);
			MT_BUG_ON(mt, 1);
		}
		last = entry;
		if (offset == mas_data_end(&mas)) {
			mas_next_node(&mas, mas_mn(&mas), U64_MAX);
			if (mas_is_overflow(&mas))
				return;
			offset = 0;
			slots = ma_slots(mte_to_node(mas.node),
					 mas_node_type(&mas, mas.node));
		} else {
			offset++;
		}

	} while (!mas_is_overflow(&mas));
}

/* mas_validate_marks() - Verify leaf marks and ancestor mark inheritance. */
static void mas_validate_marks(struct ma_state *mas)
{
	u8 *marks;
	u8 p_marks, expected;
	enum maple_type type, p_type;
	unsigned char i, end, p_slot;
	struct maple_node *node, *p_mn;

	node = mas_mn(mas);
	type = mas_node_type(mas, mas->node);
	marks = ma_marks(node, type);
	end = mas_data_end(mas);
	for (i = end + 1; i < mt_slots[type]; i++) {
		if (marks[i]) {
			pr_err("marks " PTR_FMT "[%u] beyond end %u != 0 (%x)\n",
			       node, i, end, marks[i]);
			MT_BUG_ON(mas->tree, 1);
		}
	}

	if (mte_is_leaf(mas->node)) {
		void __rcu **slots = ma_slots(node, type);

		for (i = 0; i <= end; i++) {
			if (marks[i] && !mas_slot(mas, slots, i)) {
				pr_err("NULL " PTR_FMT "[%u] has marks %x\n",
				       node, i, marks[i]);
				MT_BUG_ON(mas->tree, 1);
			}
		}
	}

	if (mte_is_root(mas->node))
		return;

	p_slot = mte_parent_slot(mas->node);
	p_mn = mte_parent(mas->node);
	p_type = mas_parent_type(mas, mas->node);
	p_marks = ma_marks(p_mn, p_type)[p_slot];
	expected = ma_marks_for_parent(node, type);
	if (p_marks != expected) {
		pr_err("marks " PTR_FMT "[%u] %x != %x\n", p_mn, p_slot,
		       p_marks, expected);
		MT_BUG_ON(mas->tree, 1);
	}
}

static void mas_validate_dense(struct ma_state *mas)
{
	enum maple_type type = mas_node_type(mas, mas->node);
	struct maple_node *node = mas_mn(mas);
	void __rcu **slots = ma_slots(node, type);
	unsigned char i, end = mas->max - mas->min;
	unsigned char count = 0;
	bool run = false;

	for (i = 0; i <= end; i++) {
		if (mas_slot(mas, slots, i)) {
			count++;
			run = false;
		} else if (!run) {
			count++;
			run = true;
		}
	}
	if (count < mt_slots[mt_leaf_type(mas->tree)]) {
		pr_err("dense " PTR_FMT " has %u entries (below leaf cap %u)\n",
		       node, count, mt_slots[mt_leaf_type(mas->tree)]);
		MT_BUG_ON(mas->tree, 1);
	}
}

/*
 * validate a maple tree by checking:
 * 1. The limits (pivots are within mas->min to mas->max)
 * 2. The gap is correctly set in the parents
 * 3. The marks are correctly set in the parents
 * 4. The NULL bit is correctly set in the parents
 */
void mt_validate(struct maple_tree *mt)
	__must_hold(mas->tree->ma_lock)
{
	unsigned char end;

	MA_STATE(mas, mt, 0, 0);
	mas_start(&mas);
	if (!mas_is_active(&mas))
		return;

	while (!mte_is_leaf(mas.node))
		mas_descend(&mas);

	while (!mas_is_overflow(&mas)) {
		MAS_WARN_ON(&mas, mte_dead_node(mas.node));
		end = mas_data_end(&mas);
		/* A dense leaf is checked by range count, not a minimum. */
		if (MAS_WARN_ON(&mas,
				(end < mas_min_slot_count(&mas, mas.node)) &&
				!mte_is_root(mas.node) &&
				!ma_is_dense(mas_node_type(&mas, mas.node)))) {
			pr_err("Invalid size %u of " PTR_FMT "\n",
			       end, mas_mn(&mas));
		}

		mas_validate_parent_slot(&mas);
		mas_validate_limits(&mas);
		if (ma_is_dense(mas_node_type(&mas, mas.node)))
			mas_validate_dense(&mas);

		mas_validate_child_slot(&mas);
		mas_validate_null(&mas);
		if (mt_is_alloc(mt))
			mas_validate_gaps(&mas);
		else if (mt_has_marks(mt))
			mas_validate_marks(&mas);
		mas_dfs_postorder(&mas, U64_MAX);
	}
	mt_validate_nulls(mt);
}
EXPORT_SYMBOL_GPL(mt_validate);

void mas_dump(const struct ma_state *mas)
{
	pr_err("MAS: tree=" PTR_FMT " enode=" PTR_FMT " ",
	       mas->tree, mas->node);
	switch (mas->status) {
	case ma_active:
		pr_err("(ma_active)");
		break;
	case ma_none:
		pr_err("(ma_none)");
		break;
	case ma_root:
		pr_err("(ma_root)");
		break;
	case ma_start:
		pr_err("(ma_start) ");
		break;
	case ma_pause:
		pr_err("(ma_pause) ");
		break;
	case ma_overflow:
		pr_err("(ma_overflow) ");
		break;
	case ma_underflow:
		pr_err("(ma_underflow) ");
		break;
	case ma_error:
		pr_err("(ma_error) ");
		break;
	}

	pr_err("Store Type: ");
	switch (mas->store_type) {
	case wr_invalid:
		pr_err("invalid store type\n");
		break;
	case wr_new_root:
		pr_err("new_root\n");
		break;
	case wr_store_root:
		pr_err("store_root\n");
		break;
	case wr_exact_fit:
		pr_err("exact_fit\n");
		break;
	case wr_split_store:
		pr_err("split_store\n");
		break;
	case wr_slot_store:
		pr_err("slot_store\n");
		break;
	case wr_append:
		pr_err("append\n");
		break;
	case wr_node_store:
		pr_err("node_store\n");
		break;
	case wr_spanning_store:
		pr_err("spanning_store\n");
		break;
	case wr_rebalance:
		pr_err("rebalance\n");
		break;
	}

	pr_err("[%u/%u] index=%llx last=%llx\n", mas->offset, mas->end,
	       (unsigned long long)mas->index, (unsigned long long)mas->last);
	pr_err("     min=%llx max=%llx sheaf=" PTR_FMT ", request %lu depth=%u, flags=%x\n",
	       (unsigned long long)mas->min, (unsigned long long)mas->max,
	       mas->sheaf, mas->node_request, mas->depth,
	       mas->mas_flags);
	if (mas->index > mas->last)
		pr_err("Check index & last\n");
}
EXPORT_SYMBOL_GPL(mas_dump);

void mas_wr_dump(const struct ma_wr_state *wr_mas)
{
	pr_err("WR_MAS: node=" PTR_FMT " r_min=%llx r_max=%llx\n",
	       wr_mas->node, (unsigned long long)wr_mas->r_min,
	       (unsigned long long)wr_mas->r_max);
	pr_err("        type=%u off_end=%u, node_end=%u, end_piv=%llx\n",
	       wr_mas->type, wr_mas->offset_end, wr_mas->mas->end,
	       (unsigned long long)wr_mas->end_piv);
}
EXPORT_SYMBOL_GPL(mas_wr_dump);

#endif /* CONFIG_DEBUG_MAPLE_TREE */
