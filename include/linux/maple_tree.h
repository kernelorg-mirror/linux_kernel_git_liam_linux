/* SPDX-License-Identifier: GPL-2.0+ */
#ifndef _LINUX_MAPLE_TREE_H
#define _LINUX_MAPLE_TREE_H
/*
 * Maple Tree - An RCU-safe adaptive tree for storing ranges
 * Copyright (c) 2018-2022 Oracle
 * Authors:     Liam R. Howlett <liam@infradead.org>
 *              Matthew Wilcox <willy@infradead.org>
 */

#include <linux/kernel.h>
#include <linux/compiler.h>
#include <linux/rcupdate.h>
#include <linux/spinlock.h>

/*
 * Allocated nodes are mutable until they have been inserted into the tree,
 * at which time they cannot change their type until they have been removed
 * from the tree and an RCU grace period has passed.
 *
 * Removed nodes have their ->parent set to point to themselves.  RCU readers
 * check ->parent before relying on the value that they loaded from the
 * slots array.  This lets us reuse the slots array for the RCU head.
 *
 * Nodes in the tree point to their parent unless bit 0 is set.
 */
#if defined(CONFIG_64BIT) || defined(BUILD_VDSO32_64)
/* 64bit sizes */
#define MAPLE_NODE_SLOTS	31	/* 256 bytes including ->parent */
#define MAPLE_DENSE_SLOTS	31	/* 256 bytes without metadata */
#define MAPLE_MDENSE_SLOTS	27	/* 251 bytes with marks, no metadata */
#define MAPLE_RANGE64_SLOTS	16	/* 256 bytes */
#define MAPLE_ARANGE64_SLOTS	10	/* 240 bytes */
#define MAPLE_MRANGE64_SLOTS	15
#define MAPLE_MRANGE32_SLOTS	19
#define MAPLE_RANGE32_SLOTS	21	/* 256 bytes, 32-bit pivots */
#define MAPLE_ARANGE32_SLOTS	15	/* 240 bytes, 32-bit pivots */

#else
/* 32bit sizes */
#define MAPLE_NODE_SLOTS	63	/* 256 bytes including ->parent */
#define MAPLE_DENSE_SLOTS	63	/* 256 bytes without metadata */
#define MAPLE_MDENSE_SLOTS	50	/* 254 bytes with marks, no metadata */
#define MAPLE_RANGE64_SLOTS	21	/* 256 bytes, 64-bit pivots */
#define MAPLE_ARANGE64_SLOTS	12	/* 248 bytes, 64-bit pivots */
#define MAPLE_MRANGE64_SLOTS	19	/* 248 bytes, 64-bit pivots */
#define MAPLE_MRANGE32_SLOTS	28
#define MAPLE_RANGE32_SLOTS	32	/* 256 bytes, 32-bit pivots */
#define MAPLE_ARANGE32_SLOTS	21	/* 240 bytes, 32-bit pivots */
#endif /* defined(CONFIG_64BIT) || defined(BUILD_VDSO32_64) */

#define MAPLE_MARK_TYPES	8

#define MAPLE_NODE_MASK		255UL

/*
 * The node->parent of the root node has bit 0 set and the rest of the pointer
 * is a pointer to the tree itself.  No more bits are available in this pointer
 * (on m68k, the data structure may only be 2-byte aligned).
 *
 * Internal non-root nodes can only have maple_range_* nodes as parents.  The
 * parent pointer is 256B aligned like all other tree nodes.  When storing a 32
 * or 64 bit values, the offset can fit into 4 bits.  The 16 bit values need an
 * extra bit to store the offset.  This extra bit comes from a reuse of the last
 * bit in the node type.  This is possible by using bit 1 to indicate if bit 2
 * is part of the type or the slot.
 *
 * Once the type is decided, the decision of an allocation range type or a
 * range type is done by examining the immutable tree flag for the
 * MT_FLAGS_ALLOC_RANGE flag.
 *
 *  Node types:
 *   0b??1 = Root
 *   0b?00 = 16 bit nodes
 *   0b010 = 32 bit nodes
 *   0b110 = 64 bit nodes
 *
 *  Slot size and location in the parent pointer:
 *   type  : slot location
 *   0b??1 : Root
 *   0b?00 : 16 bit values, type in 0-1, slot in 2-6
 *   0b010 : 32 bit values, type in 0-2, slot in 3-6
 *   0b110 : 64 bit values, type in 0-2, slot in 3-6
 */

/*
 * This metadata is used to optimize the gap updating code and in reverse
 * searching for gaps or any other code that needs to find the end of the data,
 * and on leaves tracks RCU in-place updates via seq and collide.
 */
struct maple_metadata {
	unsigned char gap;	/* offset of largest gap */
	unsigned char end;	/* end of data */
#ifdef CONFIG_64BIT
	unsigned char collide;	/* RCU reader collision flag */
	unsigned char mod_pad;	/* align seq_mod to 4-byte boundary */
	/* Atomic (seq, mod_start) word so readers never see torn mod_start. */
	union {
		struct {
			u16 seq;		/* RCU in-place sequence */
			unsigned char mod_start;/* lowest modified slot */
			unsigned char seq_pad;	/* pad u32 seq_mod to 4 bytes */
		};
		u32 seq_mod;		/* atomic (seq, mod_start) pair */
	};
#else
	union {
		struct {
			unsigned char seq;	/* RCU in-place leaf update sequence */
			unsigned char collide;	/* RCU reader collision flag */
		};
		u16 seq_mod;		/* Used for single write */
	};
#endif
};
static_assert(sizeof(struct maple_metadata) == sizeof(void *));

/*
 * Leaf nodes do not store pointers to nodes, they store user data.  Users may
 * store almost any bit pattern.  As noted above, the optimisation of storing an
 * entry at 0 in the root pointer cannot be done for data which have the bottom
 * two bits set to '10'.  We also reserve values with the bottom two bits set to
 * '10' which are below 4096 (ie 2, 6, 10 .. 4094) for internal use.  Some APIs
 * return errnos as a negative errno shifted right by two bits and the bottom
 * two bits set to '10', and while choosing to store these values in the array
 * is not an error, it may lead to confusion if you're testing for an error with
 * mas_is_err().
 *
 * Non-leaf nodes store the base type of the node pointed to (bits 3-6; the
 * tree's flags complete enum maple_type), and bit 2 is set when a NULL entry
 * lies in or below that node, so a gap search can skip a subtree without one.
 * That leaves bits 0-1 unused for now.
 *
 * In regular B-Tree terms, pivots are called keys.  The term pivot is used to
 * indicate that the tree is specifying ranges,  Pivots may appear in the
 * subtree with an entry attached to the value whereas keys are unique to a
 * specific position of a B-tree.  Pivot values are inclusive of the slot with
 * the same index.  A pivot is stored as its delta from the node's implied
 * minimum, so a 32-bit pivot node is one whose range fits in 32 bits.  An
 * unused pivot holds all ones, above any delta, so a scan of the pivots stops
 * on it.
 */

struct maple_range_64 {
	struct maple_pnode *parent;
	u64 pivot[MAPLE_RANGE64_SLOTS - 1];
	union {
		void __rcu *slot[MAPLE_RANGE64_SLOTS];
		struct {
			void __rcu *pad[MAPLE_RANGE64_SLOTS - 1];
			struct maple_metadata meta;
		};
	};
};

/*
 * At tree creation time, the user can specify that they're willing to trade off
 * storing fewer entries in a tree in return for storing more information in
 * each node.
 *
 * The maple tree supports recording the largest range of NULL entries available
 * in this node, also called gaps.  This optimises the tree for allocating a
 * range.
 */
struct maple_arange_64 {
	struct maple_pnode *parent;
	u64 pivot[MAPLE_ARANGE64_SLOTS - 1];
	void __rcu *slot[MAPLE_ARANGE64_SLOTS];
	u64 gap[MAPLE_ARANGE64_SLOTS];
	struct maple_metadata meta;
};

/*
 * The maple tree supports recording up to 8 'marks' on each entry.  This is
 * optimised for searching for entries with a given mark within a range.
 */
struct maple_mrange_64 {
	struct maple_pnode *parent;
	u64 pivot[MAPLE_MRANGE64_SLOTS - 1];
	union {
		void __rcu *slot[MAPLE_MRANGE64_SLOTS];
		struct {
			void __rcu *pad[MAPLE_MRANGE64_SLOTS - 1];
			struct maple_metadata meta;
		};
	};
	uint8_t mark[MAPLE_MRANGE64_SLOTS];
};

/* Range node using 32-bit delta pivots for nodes spanning <= U32_MAX. */
struct maple_range_32 {
	struct maple_pnode *parent;
	u32 pivot[MAPLE_RANGE32_SLOTS - 1];
	union {
		void __rcu *slot[MAPLE_RANGE32_SLOTS];
		struct {
			void __rcu *pad[MAPLE_RANGE32_SLOTS - 1];
			struct maple_metadata meta;
		};
	};
};

struct maple_arange_32 {
	struct maple_pnode *parent;
	u32 pivot[MAPLE_ARANGE32_SLOTS - 1];
	void __rcu *slot[MAPLE_ARANGE32_SLOTS];
	u32 gap[MAPLE_ARANGE32_SLOTS];
	struct maple_metadata meta;
};

/* A marks node whose pivots fit in 32 bits.  See maple_mrange_64. */
struct maple_mrange_32 {
	struct maple_pnode *parent;
	u32 pivot[MAPLE_MRANGE32_SLOTS - 1];
	union {
		void __rcu *slot[MAPLE_MRANGE32_SLOTS];
		struct {
			void __rcu *pad[MAPLE_MRANGE32_SLOTS - 1];
			struct maple_metadata meta;
		};
	};
	uint8_t mark[MAPLE_MRANGE32_SLOTS];
};

/*
 * Dense leaves have no pivots or metadata: slot i holds index min + i (a
 * single entry or part of a NULL run).
 */
struct maple_dense {
	struct maple_pnode *parent;
	void __rcu *slot[MAPLE_DENSE_SLOTS];
};

/* A dense leaf with a mark per slot.  See maple_dense. */
struct maple_mdense {
	struct maple_pnode *parent;
	void __rcu *slot[MAPLE_MDENSE_SLOTS];
	uint8_t mark[MAPLE_MDENSE_SLOTS];
};

struct maple_topiary {
	struct maple_pnode *parent;
	struct maple_enode *next; /* Overlaps the pivot */
};

/*
 * Encoded nodes store a 4-bit base type; leaves precede maple_range_64 so
 * ma_is_leaf() is a single compare.  MAPLE_TYPE_ALLOC and MAPLE_TYPE_MARKS sit
 * above MAPLE_NODE_TYPE_MASK to complete the node type from the tree flags.
 */
#define MAPLE_NODE_TYPE_MASK	0x0F
#define MAPLE_NODE_TYPE_SHIFT	0x03
#define MAPLE_TYPE_ALLOC	0x10
#define MAPLE_TYPE_MARKS	0x20

enum maple_type {
	maple_invalid,
	maple_leaf_64,
	maple_leaf_32,
	maple_dense,
	maple_range_64,
	maple_range_32,
	maple_copy,	/* Never encoded; keep it the last base type */
	maple_arange_64	= maple_range_64 | MAPLE_TYPE_ALLOC,
	maple_arange_32	= maple_range_32 | MAPLE_TYPE_ALLOC,
	maple_mleaf_64	= maple_leaf_64 | MAPLE_TYPE_MARKS,
	maple_mleaf_32	= maple_leaf_32 | MAPLE_TYPE_MARKS,
	maple_mdense	= maple_dense | MAPLE_TYPE_MARKS,
	maple_mrange_64	= maple_range_64 | MAPLE_TYPE_MARKS,
	maple_mrange_32	= maple_range_32 | MAPLE_TYPE_MARKS,
};

static_assert(maple_copy <= MAPLE_NODE_TYPE_MASK);

enum store_type {
	wr_invalid,
	wr_new_root,
	wr_store_root,
	wr_exact_fit,
	wr_spanning_store,
	wr_split_store,
	wr_rebalance,
	wr_append,
	wr_node_store,
	wr_slot_store,
};

struct maple_copy {
	/*
	 * min, max, and pivots are values
	 * start, end, split are indexes into arrays
	 * data is a size
	 */

	struct {
		struct maple_node *node;
		u64 max;
		enum maple_type mt;
		unsigned char size;
	} dst[3];
	struct {
		struct maple_node *node;
		u64 max;
		unsigned char start;
		unsigned char end;
		enum maple_type mt;
	} src[4];
	/* Simulated node */
	void __rcu *slot[3];
	union {
		u64 gap[3];
		uint8_t mark[3];
	};
	u64 min;
	union {
		u64 pivot[3];
		struct {
			u64 _pad[2];
			u64 max;
		};
	};
	unsigned char end;

	/*Avoid passing these around */
	unsigned char s_count;
	unsigned char d_count;
	unsigned char split;
	unsigned char data;
	unsigned char height;
};

static_assert(sizeof(struct maple_copy) <= 256);

/**
 * DOC: Maple tree flags
 *
 * * MT_FLAGS_HEIGHT_MASK	- The mask for the maple tree height value
 * * MT_FLAGS_LOCK_MASK		- How the mt_lock is used
 * * MT_FLAGS_LOCK_IRQ		- Acquired irq-safe
 * * MT_FLAGS_LOCK_BH		- Acquired bh-safe
 * * MT_FLAGS_LOCK_EXTERN	- mt_lock is not used
 * * MT_FLAGS_USE_RCU		- Operate in RCU mode
 * * MT_FLAGS_ALLOC_WRAPPED	- Allocator wrapped around ID space
 * * MT_FLAGS_ALLOC_RANGE	- Track gaps in this tree
 * * MT_FLAGS_MARKS		- Track marks on entries
 * * MT_FLAGS_SECONDARY_STORAGE - Mask to indicate tree has secondary per-slot metadata
 *
 * MAPLE_HEIGHT_MAX	The largest height that can be stored
 */
#define MT_FLAGS_HEIGHT_MASK	0x1F
#define MT_FLAGS_LOCK_MASK	0x60
#define MT_FLAGS_LOCK_IRQ	0x20
#define MT_FLAGS_LOCK_BH	0x40
#define MT_FLAGS_LOCK_EXTERN	0x60
#define MT_FLAGS_USE_RCU	0x80
#define MT_FLAGS_ALLOC_WRAPPED	0x100
#define MT_FLAGS_ALLOC_RANGE	0x200
#define MT_FLAGS_MARKS		0x400
#define MT_FLAGS_SECONDARY_STORAGE	(MT_FLAGS_ALLOC_RANGE | MT_FLAGS_MARKS)

/* The secondary storage flags, shifted down, are the tree's type bits. */
#define MT_FLAGS_TYPE_SHIFT	5
static_assert(MT_FLAGS_ALLOC_RANGE >> MT_FLAGS_TYPE_SHIFT == MAPLE_TYPE_ALLOC);
static_assert(MT_FLAGS_MARKS >> MT_FLAGS_TYPE_SHIFT == MAPLE_TYPE_MARKS);

typedef uint8_t mt_mark_t;

#define MT_MARK_0		((mt_mark_t)0U)
#define MT_MARK_1		((mt_mark_t)1U)
#define MT_MARK_2		((mt_mark_t)2U)
#define MT_MARK_3		((mt_mark_t)3U)
#define MT_MARK_4		((mt_mark_t)4U)
#define MT_MARK_5		((mt_mark_t)5U)
#define MT_MARK_6		((mt_mark_t)6U)
#define MT_MARK_7		((mt_mark_t)7U)
#define MT_MARK_MAX		((mt_mark_t)(MAPLE_MARK_TYPES - 1))
#define MT_PRESENT		((mt_mark_t)MAPLE_MARK_TYPES)

#define MAPLE_HEIGHT_MAX	31


#define MAPLE_RESERVED_RANGE	4096

#ifdef CONFIG_LOCKDEP
#define mt_lock_is_held(mt)                                             \
	(!(mt)->ma_external_lock || lock_is_held((mt)->ma_external_lock))

#define mt_write_lock_is_held(mt)					\
	(!(mt)->ma_external_lock ||					\
	 lock_is_held_type((mt)->ma_external_lock, 0))

#define mt_set_external_lock(mt, lock)					\
	(mt)->ma_external_lock = &(lock)->dep_map

#define mt_on_stack(mt)			(mt).ma_external_lock = NULL
#else
#define mt_lock_is_held(mt)		1
#define mt_write_lock_is_held(mt)	1
#define mt_set_external_lock(mt, lock)	do { } while (0)
#define mt_on_stack(mt)			do { } while (0)
#endif

/*
 * If the tree contains a single entry at index 0, it is usually stored in
 * tree->ma_root.  To optimise for the page cache, an entry which ends in '00',
 * '01' or '11' is stored in the root, but an entry which ends in '10' will be
 * stored in a node.  Bits 3-6 store the node's base type.
 *
 * The flags are used both to store some immutable information about this tree
 * (set at tree creation time) and dynamic information set under the spinlock.
 *
 * Another use of flags are to indicate global states of the tree.  This is the
 * case with the MT_FLAGS_USE_RCU flag, which indicates the tree is currently in
 * RCU mode.  This mode was added to allow the tree to reuse nodes instead of
 * re-allocating and RCU freeing nodes when there is a single user.
 */
struct maple_tree {
	union {
		spinlock_t		ma_lock;
#ifdef CONFIG_LOCKDEP
		struct lockdep_map	*ma_external_lock;
#endif
	};
	unsigned int	ma_flags;
	void __rcu      *ma_root;
};

/**
 * MTREE_INIT() - Initialize a maple tree
 * @name: The maple tree name
 * @__flags: The maple tree flags
 *
 */
#define MTREE_INIT(name, __flags) {					\
	.ma_lock = __SPIN_LOCK_UNLOCKED((name).ma_lock),		\
	.ma_flags = __flags,						\
	.ma_root = NULL,						\
}

/**
 * MTREE_INIT_EXT() - Initialize a maple tree with an external lock.
 * @name: The tree name
 * @__flags: The maple tree flags
 * @__lock: The external lock
 */
#ifdef CONFIG_LOCKDEP
#define MTREE_INIT_EXT(name, __flags, __lock) {				\
	.ma_external_lock = &(__lock).dep_map,				\
	.ma_flags = (__flags),						\
	.ma_root = NULL,						\
}
#else
#define MTREE_INIT_EXT(name, __flags, __lock)	MTREE_INIT(name, __flags)
#endif

#define DEFINE_MTREE(name)						\
	struct maple_tree name = MTREE_INIT(name, 0);		\
	ASSERT_STATIC_STORAGE(name)

#define mtree_lock(mt)		spin_lock((&(mt)->ma_lock))
#define mtree_lock_nested(mt, subclass) \
		spin_lock_nested((&(mt)->ma_lock), subclass)
#define mtree_unlock(mt)	spin_unlock((&(mt)->ma_lock))

/*
 * The Maple Tree squeezes various bits in at various points which aren't
 * necessarily obvious.  Usually, this is done by observing that pointers are
 * N-byte aligned and thus the bottom log_2(N) bits are available for use.  We
 * don't use the high bits of pointers to store additional information because
 * we don't know what bits are unused on any given architecture.
 *
 * Nodes are 256 bytes in size and are also aligned to 256 bytes, giving us 8
 * low bits for our own purposes.  Nodes are currently of 5 types:
 * 1. Single pointer (Range is 0-0)
 * 2. Non-leaf Allocation Range nodes
 * 3. Non-leaf Range nodes
 * 4. Leaf Range nodes
 * 5. Dense leaf nodes, which hold one index per slot and have no pivots
 *
 * The range and leaf range nodes come in a marks variant, which has a byte of
 * marks per slot, and in a 32-bit pivot variant for trees within U32_MAX.  All
 * nodes consist of a number of node slots, pivots, and a parent pointer.
 *
 * maple_copy is never in the tree, it's an internal type for writes.
 */

struct maple_node {
	union {
		struct {
			struct maple_pnode *parent;
			void __rcu *slot[MAPLE_NODE_SLOTS];
		};
		struct {
			void *pad;
			struct rcu_head rcu;
			struct maple_enode *piv_parent;
			unsigned char parent_slot;
			enum maple_type type;
			unsigned char slot_len;
			unsigned int ma_flags;
		};
		struct maple_range_64 mr64;
		struct maple_arange_64 ma64;
		struct maple_mrange_64 mm64;
		struct maple_range_32 mr32;
		struct maple_arange_32 ma32;
		struct maple_mrange_32 mm32;
		struct maple_dense dense;
		struct maple_mdense mdense;
		struct maple_copy cp;
	};
};

/*
 * More complicated stores can cause two nodes to become one or three and
 * potentially alter the height of the tree.  Either half of the tree may need
 * to be rebalanced against the other.  The ma_topiary struct is used to track
 * which nodes have been 'cut' from the tree so that the change can be done
 * safely at a later date.  This is done to support RCU.
 */
struct ma_topiary {
	struct maple_enode *head;
	struct maple_enode *tail;
	struct maple_tree *mtree;
};

void *mtree_load(struct maple_tree *mt, unsigned long index);

int mtree_insert(struct maple_tree *mt, unsigned long index,
		void *entry, gfp_t gfp);
int mtree_insert_range(struct maple_tree *mt, unsigned long first,
		unsigned long last, void *entry, gfp_t gfp);
int mtree_alloc_range(struct maple_tree *mt, unsigned long *startp,
		void *entry, unsigned long size, unsigned long min,
		unsigned long max, gfp_t gfp);
int mtree_alloc_cyclic(struct maple_tree *mt, unsigned long *startp,
		void *entry, unsigned long range_lo, unsigned long range_hi,
		unsigned long *next, gfp_t gfp);
int mtree_alloc_rrange(struct maple_tree *mt, unsigned long *startp,
		void *entry, unsigned long size, unsigned long min,
		unsigned long max, gfp_t gfp);

int mtree_store_range(struct maple_tree *mt, unsigned long first,
		      unsigned long last, void *entry, gfp_t gfp);
int mtree_store(struct maple_tree *mt, unsigned long index,
		void *entry, gfp_t gfp);
void *mtree_erase(struct maple_tree *mt, unsigned long index);
bool mtree_get_mark(struct maple_tree *mt, unsigned long index,
		    mt_mark_t mark);
int mtree_set_mark(struct maple_tree *mt, unsigned long index,
		   mt_mark_t mark);
int mtree_clear_mark(struct maple_tree *mt, unsigned long index,
		     mt_mark_t mark);
bool mt_marked(struct maple_tree *mt, mt_mark_t mark);
void *mt_find_marked(struct maple_tree *mt, unsigned long *index,
		     unsigned long max, mt_mark_t mark);
void *mt_find_after_marked(struct maple_tree *mt, unsigned long *index,
			   unsigned long max, mt_mark_t mark);

int mtree_dup(struct maple_tree *mt, struct maple_tree *new, gfp_t gfp);
int __mt_dup(struct maple_tree *mt, struct maple_tree *new, gfp_t gfp);

void mtree_destroy(struct maple_tree *mt);
void __mt_destroy(struct maple_tree *mt);

/*
 * Indexes are 64-bit on all architectures; unsigned long calls cover
 * 0..ULONG_MAX and _u64 variants reach U64_MAX.
 */
void *mtree_load_u64(struct maple_tree *mt, u64 index);
int mtree_store_range_u64(struct maple_tree *mt, u64 first, u64 last,
		void *entry, gfp_t gfp);
int mtree_store_u64(struct maple_tree *mt, u64 index, void *entry, gfp_t gfp);
int mtree_insert_range_u64(struct maple_tree *mt, u64 first, u64 last,
		void *entry, gfp_t gfp);
int mtree_insert_u64(struct maple_tree *mt, u64 index, void *entry, gfp_t gfp);
void *mtree_erase_u64(struct maple_tree *mt, u64 index);
int mtree_alloc_range_u64(struct maple_tree *mt, u64 *startp, void *entry,
		u64 size, u64 min, u64 max, gfp_t gfp);
int mtree_alloc_cyclic_u64(struct maple_tree *mt, u64 *startp, void *entry,
		u64 range_lo, u64 range_hi, u64 *next, gfp_t gfp);
int mtree_alloc_rrange_u64(struct maple_tree *mt, u64 *startp, void *entry,
		u64 size, u64 min, u64 max, gfp_t gfp);
bool mtree_get_mark_u64(struct maple_tree *mt, u64 index, mt_mark_t mark);
int mtree_set_mark_u64(struct maple_tree *mt, u64 index, mt_mark_t mark);
int mtree_clear_mark_u64(struct maple_tree *mt, u64 index, mt_mark_t mark);
void *mt_find_marked_u64(struct maple_tree *mt, u64 *index, u64 max,
		mt_mark_t mark);
void *mt_find_after_marked_u64(struct maple_tree *mt, u64 *index, u64 max,
		mt_mark_t mark);

/**
 * mtree_empty() - Determine if a tree has any present entries.
 * @mt: Maple Tree.
 *
 * Context: Any context.
 * Return: %true if the tree contains only NULL pointers.
 */
static inline bool mtree_empty(const struct maple_tree *mt)
{
	return mt->ma_root == NULL;
}

static inline bool mt_get_mark(struct maple_tree *mt, unsigned long index,
		       mt_mark_t mark)
{
	return mtree_get_mark(mt, index, mark);
}

static inline int mt_set_mark(struct maple_tree *mt, unsigned long index,
		       mt_mark_t mark)
{
	return mtree_set_mark(mt, index, mark);
}

static inline int mt_clear_mark(struct maple_tree *mt, unsigned long index,
			 mt_mark_t mark)
{
	return mtree_clear_mark(mt, index, mark);
}

/* Advanced API */

/*
 * Maple State Status
 * ma_active means the maple state is pointing to a node and offset and can
 * continue operating on the tree.
 * ma_start means we have not searched the tree.
 * ma_root means we have searched the tree and the entry we found lives in
 * the root of the tree (ie it has index 0, length 1 and is the only entry in
 * the tree).
 * ma_none means we have searched the tree and there is no node in the
 * tree for this entry.  For example, we searched for index 1 in an empty
 * tree.  Or we have a tree which points to a full leaf node and we
 * searched for an entry which is larger than can be contained in that
 * leaf node.
 * ma_pause means the data within the maple state may be stale, restart the
 * operation
 * ma_overflow means the search has reached the upper limit of the search
 * ma_underflow means the search has reached the lower limit of the search
 * ma_error means there was an error, check the node for the error number.
 */
enum maple_status {
	ma_active,
	ma_start,
	ma_root,
	ma_none,
	ma_pause,
	ma_overflow,
	ma_underflow,
	ma_error,
};

/*
 * The maple state is defined in the struct ma_state and is used to keep track
 * of information during operations, and even between operations when using the
 * advanced API.
 *
 * If state->node has bit 0 set then it references a tree location which is not
 * a node (eg the root).  If bit 1 is set, the rest of the bits are a negative
 * errno.  Bit 2 is the NULL bit, carried by every node pointer the tree holds
 * in a slot or the root; a pointer built from a child's parent pointer does
 * not have it.  Bits 3-6 indicate the node's base type, which state->tree_type
 * completes.
 *
 * state->alloc either has a request number of nodes or an allocated node.  If
 * stat->alloc has a requested number of nodes, the first bit will be set (0x1)
 * and the remaining bits are the value.  If state->alloc is a node, then the
 * node will be of type maple_alloc.  maple_alloc has MAPLE_NODE_SLOTS - 1 for
 * storing more allocated nodes, a total number of nodes allocated, and the
 * node_count in this node.  node_count is the number of allocated nodes in this
 * node.  The scaling beyond MAPLE_NODE_SLOTS - 1 is handled by storing further
 * nodes into state->alloc->slot[0]'s node.  Nodes are taken from state->alloc
 * by removing a node from the state->alloc node until state->alloc->node_count
 * is 1, when state->alloc is returned and the state->alloc->slot[0] is promoted
 * to state->alloc.  Nodes are pushed onto state->alloc by putting the current
 * state->alloc into the pushed node's slot[0].
 *
 * The state also contains the implied min/max of the state->node, the depth of
 * this search, and the offset. The implied min/max are either from the parent
 * node or are 0-oo for the root node.  The depth is incremented or decremented
 * every time a node is walked down or up.  The offset is the slot/pivot of
 * interest in the node - either for reading or writing.
 *
 * When returning a value the maple state index and last respectively contain
 * the start and end of the range for the entry.  Ranges are inclusive in the
 * Maple Tree.
 *
 * The status of the state is used to determine how the next action should treat
 * the state.  For instance, if the status is ma_start then the next action
 * should start at the root of the tree and walk down.  If the status is
 * ma_pause then the node may be stale data and should be discarded.  If the
 * status is ma_overflow, then the last action hit the upper limit.
 *
 */
struct ma_state {
	struct maple_tree *tree;	/* The tree we're operating in */
	u64 index;			/* The index we're operating on - range start */
	u64 last;			/* The last index we're operating on - range end */
	struct maple_enode *node;	/* The node containing this entry */
	u64 min;			/* The minimum index of this node - implied pivot min */
	u64 max;			/* The maximum index of this node - implied pivot max */
	struct slab_sheaf *sheaf;	/* Allocated nodes for this operation */
	struct maple_node *alloc;	/* A single allocated node for fast path writes */
	unsigned long node_request;	/* The number of nodes to allocate for this operation */
	enum maple_status status;	/* The status of the state (active, start, none, etc) */
	unsigned char depth;		/* depth of tree descent during write */
	unsigned char offset;
	unsigned char mas_flags;
	unsigned char end;		/* The end of the node */
	bool root_64b;			/* Root holds 64-bit pivots */
	unsigned char tree_type;	/* The tree's secondary storage bits */
	u16 seq;			/* Leaf meta.seq observed on entry */
	enum store_type store_type;	/* The type of store needed for this operation */
#ifdef CONFIG_LOCKDEP
	u32 ld_seq;
#ifdef CONFIG_RCU_STRICT_GRACE_PERIOD
	unsigned long rcu_gp;
#endif /* CONFIG_RCU_STRICT_GRACE_PERIOD */
#endif /* CONFIG_LOCKDEP */
};

struct ma_wr_state {
	struct ma_state *mas;
	struct maple_node *node;	/* Decoded mas->node */
	u64 r_min;			/* range min */
	u64 r_max;			/* range max */
	enum maple_type type;		/* mas->node type */
	unsigned char offset_end;	/* The offset where the write ends */
	union {
		u64 *pivots;		/* node pivots (64-bit node) */
		u32 *pivots32;		/* node pivots (32-bit node) */
	};
	u64 end_piv;			/* The pivot at the offset end */
	void __rcu **slots;		/* mas->node->slots pointer */
	void *entry;			/* The entry to write */
	void *content;			/* The existing entry that is being overwritten */
	unsigned char vacant_height;	/* Height of lowest node with free space */
	unsigned char sufficient_height;/* Height of lowest node with min sufficiency + 1 nodes */
	unsigned char span_nodes;	/* Nodes per level for spanning store */
};

#define mas_lock(mas)           spin_lock(&((mas)->tree->ma_lock))
#define mas_lock_irqsave(mas, flags) \
		spin_lock_irqsave(&((mas)->tree->ma_lock), flags)
#define mas_lock_nested(mas, subclass) \
		spin_lock_nested(&((mas)->tree->ma_lock), subclass)
#define mas_unlock(mas)         spin_unlock(&((mas)->tree->ma_lock))
#define mas_unlock_irqrestore(mas, flags) \
		spin_unlock_irqrestore(&((mas)->tree->ma_lock), flags)

/*
 * Special values for ma_state.node.
 * MA_ERROR represents an errno.  After dropping the lock and attempting
 * to resolve the error, the walk would have to be restarted from the
 * top of the tree as the tree may have been modified.
 */
#define MA_ERROR(err) \
		((struct maple_enode *)(((unsigned long)err << 2) | 2UL))

/*
 * When changing MA_STATE, remember to also change rust/kernel/maple_tree.rs
 */
#define MA_STATE(name, mt, first, end)					\
	struct ma_state name = {					\
		.tree = mt,						\
		.index = first,						\
		.last = end,						\
		.node = NULL,						\
		.status = ma_start,					\
		.min = 0,						\
		.max = U64_MAX,						\
		.sheaf = NULL,						\
		.alloc = NULL,						\
		.node_request = 0,					\
		.mas_flags = 0,						\
		.store_type = wr_invalid,				\
	}

#define MA_WR_STATE(name, ma_state, wr_entry)				\
	struct ma_wr_state name = {					\
		.mas = ma_state,					\
		.content = NULL,					\
		.entry = wr_entry,					\
		.vacant_height = 0,					\
		.sufficient_height = 0					\
	}

#define MA_TOPIARY(name, tree)						\
	struct ma_topiary name = {					\
		.head = NULL,						\
		.tail = NULL,						\
		.mtree = tree,						\
	}

void *mas_walk(struct ma_state *mas);
void *mas_store(struct ma_state *mas, void *entry);
void mas_replace_entry(struct ma_state *mas, void *entry);
void *mas_erase(struct ma_state *mas);
int mas_store_gfp(struct ma_state *mas, void *entry, gfp_t gfp);
void mas_store_prealloc(struct ma_state *mas, void *entry);
bool mas_get_mark(struct ma_state *mas, mt_mark_t mark);
void mas_set_mark(struct ma_state *mas, mt_mark_t mark);
void mas_clear_mark(struct ma_state *mas, mt_mark_t mark);
/* The advanced API takes u64 limits, matching the maple state. */
void *mas_find_marked(struct ma_state *mas, u64 max, mt_mark_t mark);
void *mas_find_marked_rev(struct ma_state *mas, u64 min, mt_mark_t mark);
void *mas_find(struct ma_state *mas, u64 max);
void *mas_find_range(struct ma_state *mas, u64 max);
void *mas_find_rev(struct ma_state *mas, u64 min);
void *mas_find_range_rev(struct ma_state *mas, u64 min);
int mas_preallocate(struct ma_state *mas, void *entry, gfp_t gfp);
int mas_alloc_cyclic(struct ma_state *mas, u64 *startp, void *entry,
		u64 range_lo, u64 range_hi, u64 *next, gfp_t gfp);

bool __mas_nomem(struct ma_state *mas, gfp_t gfp);
bool mas_nomem_nofail(struct ma_state *mas, u64 index,
		      u64 last);
void mas_pause(struct ma_state *mas);
void maple_tree_init(void);
void mas_destroy(struct ma_state *mas);

void *mas_prev(struct ma_state *mas, u64 min);
void *mas_prev_range(struct ma_state *mas, u64 min);
void *mas_next(struct ma_state *mas, u64 max);
void *mas_next_range(struct ma_state *mas, u64 max);

int mas_empty_area(struct ma_state *mas, u64 min, u64 max, u64 size);
/*
 * This finds an empty area from the highest address to the lowest.
 * AKA "Topdown" version,
 */
int mas_empty_area_rev(struct ma_state *mas, u64 min, u64 max, u64 size);

static inline void mas_init(struct ma_state *mas, struct maple_tree *tree,
			    u64 addr)
{
	memset(mas, 0, sizeof(struct ma_state));
	mas->tree = tree;
	mas->index = mas->last = addr;
	mas->max = U64_MAX;
	mas->status = ma_start;
	mas->node = NULL;
}

static inline bool mas_is_active(struct ma_state *mas)
{
	return mas->status == ma_active;
}

static inline bool mas_is_err(struct ma_state *mas)
{
	return mas->status == ma_error;
}

/**
 * mas_nomem() - Check if there was an error allocating and do the allocation
 * if necessary.
 * @mas: The maple state
 * @gfp: The GFP_FLAGS to use for allocations
 *
 * Return: False on no memory.  True otherwise (partial success as well)
 */
static inline bool mas_nomem(struct ma_state *mas, gfp_t gfp)
{
	if (likely(!mas_is_err(mas)))
		return false;

	return __mas_nomem(mas, gfp);
}

/*
 * mas_tree_max() - Current physical tree ceiling (U32_MAX while born-32,
 * U64_MAX once promoted).
 */
static __always_inline u64 mas_tree_max(const struct ma_state *mas)
{
	return mas->root_64b ? U64_MAX : U32_MAX;
}

/**
 * mas_reset() - Reset a Maple Tree operation state.
 * @mas: Maple Tree operation state.
 *
 * Resets the error or walk state of the @mas so future walks of the
 * array will start from the root.  Use this if you have dropped the
 * lock and want to reuse the ma_state.
 *
 * Context: Any context.
 */
static __always_inline void mas_reset(struct ma_state *mas)
{
	mas->status = ma_start;
	mas->node = NULL;
}

/**
 * mas_for_each() - Iterate over a range of the maple tree.
 * @__mas: Maple Tree operation state (maple_state)
 * @__entry: Entry retrieved from the tree
 * @__max: maximum index to retrieve from the tree
 *
 * When returned, mas->index and mas->last will hold the entire range for the
 * entry.
 *
 * Note: may return the zero entry.
 */
#define mas_for_each(__mas, __entry, __max) \
	while (((__entry) = mas_find((__mas), (__max))) != NULL)

#define mas_for_each_marked(__mas, __entry, __max, __mark) \
	while (((__entry) = mas_find_marked((__mas), (__max), (__mark))) != NULL)
/**
 * mas_for_each_rev() - Iterate over a range of the maple tree in reverse order.
 * @__mas: Maple Tree operation state (maple_state)
 * @__entry: Entry retrieved from the tree
 * @__min: minimum index to retrieve from the tree
 *
 * When returned, mas->index and mas->last will hold the entire range for the
 * entry.
 *
 * Note: may return the zero entry.
 */
#define mas_for_each_rev(__mas, __entry, __min) \
	while (((__entry) = mas_find_rev((__mas), (__min))) != NULL)

#define mas_for_each_marked_rev(__mas, __entry, __min, __mark) \
	while (((__entry) = mas_find_marked_rev((__mas), (__min), (__mark))) != NULL)

#ifdef CONFIG_DEBUG_MAPLE_TREE
enum mt_dump_format {
	mt_dump_dec,
	mt_dump_hex,
};

extern atomic_t maple_tree_tests_run;
extern atomic_t maple_tree_tests_passed;

void mt_dump(const struct maple_tree *mt, enum mt_dump_format format);
void mas_dump(const struct ma_state *mas);
void mas_wr_dump(const struct ma_wr_state *wr_mas);
void mt_validate(struct maple_tree *mt);
void mt_cache_shrink(void);
#define MT_BUG_ON(__tree, __x) do {					\
	atomic_inc(&maple_tree_tests_run);				\
	if (__x) {							\
		pr_info("BUG at %s:%d (%u)\n",				\
		__func__, __LINE__, __x);				\
		mt_dump(__tree, mt_dump_hex);				\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
		BUG_ON(1);						\
	} else {							\
		atomic_inc(&maple_tree_tests_passed);			\
	}								\
} while (0)

#define MAS_BUG_ON(__mas, __x) do {					\
	atomic_inc(&maple_tree_tests_run);				\
	if (__x) {							\
		pr_info("BUG at %s:%d (%u)\n",				\
		__func__, __LINE__, __x);				\
		mas_dump(__mas);					\
		mt_dump((__mas)->tree, mt_dump_hex);			\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
		BUG_ON(1);						\
	} else {							\
		atomic_inc(&maple_tree_tests_passed);			\
	}								\
} while (0)

#define MAS_WR_BUG_ON(__wrmas, __x) do {				\
	atomic_inc(&maple_tree_tests_run);				\
	if (__x) {							\
		pr_info("BUG at %s:%d (%u)\n",				\
		__func__, __LINE__, __x);				\
		mas_wr_dump(__wrmas);					\
		mas_dump((__wrmas)->mas);				\
		mt_dump((__wrmas)->mas->tree, mt_dump_hex);		\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
		BUG_ON(1);						\
	} else {							\
		atomic_inc(&maple_tree_tests_passed);			\
	}								\
} while (0)

#define MT_WARN_ON(__tree, __x)  ({					\
	int ret = !!(__x);						\
	atomic_inc(&maple_tree_tests_run);				\
	if (!ret) {							\
		atomic_inc(&maple_tree_tests_passed);			\
	} else if (__ONCE_LITE_IF(ret)) {				\
		pr_info("WARN at %s:%d\n",				\
		__func__, __LINE__);					\
		mt_dump(__tree, mt_dump_hex);				\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
		WARN_ON(1);						\
	}								\
	unlikely(ret);							\
})

#define MAS_WARN_ON(__mas, __x) ({					\
	int ret = !!(__x);						\
	atomic_inc(&maple_tree_tests_run);				\
	if (!ret) {							\
		atomic_inc(&maple_tree_tests_passed);			\
	} else if (__ONCE_LITE_IF(ret)) {				\
		pr_info("WARN at %s:%d\n",				\
		__func__, __LINE__);					\
		mas_dump(__mas);					\
		mt_dump((__mas)->tree, mt_dump_hex);			\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
		WARN_ON(1);						\
	}								\
	unlikely(ret);							\
})

#define MAS_WR_WARN_ON(__wrmas, __x) ({					\
	int ret = !!(__x);						\
	atomic_inc(&maple_tree_tests_run);				\
	if (!ret) {							\
		atomic_inc(&maple_tree_tests_passed);			\
	} else if (__ONCE_LITE_IF(ret)) {				\
		pr_info("WARN at %s:%d\n",				\
		__func__, __LINE__);					\
		mas_wr_dump(__wrmas);					\
		mas_dump((__wrmas)->mas);				\
		mt_dump((__wrmas)->mas->tree, mt_dump_hex);		\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
		WARN_ON(1);						\
	}								\
	unlikely(ret);							\
})
#else
#define MT_BUG_ON(__tree, __x)		BUG_ON(__x)
#define MAS_BUG_ON(__mas, __x)		BUG_ON(__x)
#define MAS_WR_BUG_ON(__mas, __x)	BUG_ON(__x)
#define MT_WARN_ON(__tree, __x)		WARN_ON_ONCE(__x)
#define MAS_WARN_ON(__mas, __x)		WARN_ON_ONCE(__x)
#define MAS_WR_WARN_ON(__mas, __x)	WARN_ON_ONCE(__x)
#endif /* CONFIG_DEBUG_MAPLE_TREE */

/**
 * __mas_set_range() - Set up Maple Tree operation state to a sub-range of the
 * current location.
 * @mas: Maple Tree operation state.
 * @start: New start of range in the Maple Tree.
 * @last: New end of range in the Maple Tree.
 *
 * set the internal maple state values to a sub-range.
 * Please use mas_set_range() if you do not know where you are in the tree.
 */
static inline void __mas_set_range(struct ma_state *mas, u64 start,
		u64 last)
{
	/* Ensure the range starts within the current slot */
	MAS_WARN_ON(mas, mas_is_active(mas) &&
		   (mas->index > start || mas->last < start));
	mas->index = start;
	mas->last = last;
}

/**
 * mas_set_range() - Set up Maple Tree operation state for a different index.
 * @mas: Maple Tree operation state.
 * @start: New start of range in the Maple Tree.
 * @last: New end of range in the Maple Tree.
 *
 * Move the operation state to refer to a different range.  This will
 * have the effect of starting a walk from the top; see mas_next()
 * to move to an adjacent index.
 */
static inline
void mas_set_range(struct ma_state *mas, u64 start, u64 last)
{
	mas_reset(mas);
	__mas_set_range(mas, start, last);
}

/**
 * mas_set() - Set up Maple Tree operation state for a different index.
 * @mas: Maple Tree operation state.
 * @index: New index into the Maple Tree.
 *
 * Move the operation state to refer to a different index.  This will
 * have the effect of starting a walk from the top; see mas_next()
 * to move to an adjacent index.
 */
static inline void mas_set(struct ma_state *mas, u64 index)
{
	mas_set_range(mas, index, index);
}

/**
 * mas_index_ulong() - The start of the range as an unsigned long.
 * @mas: Maple Tree operation state.
 *
 * On 32-bit, an index above ULONG_MAX warns once and is truncated.
 *
 * Return: @mas->index cast to unsigned long.
 */
static inline unsigned long mas_index_ulong(const struct ma_state *mas)
{
#ifndef CONFIG_64BIT
	WARN_ON_ONCE(mas->index > ULONG_MAX);
#endif
	return (unsigned long)mas->index;
}

/**
 * mas_last_ulong() - The end of the range as an unsigned long.
 * @mas: Maple Tree operation state.
 *
 * On 32-bit, an end above ULONG_MAX warns once and is truncated.
 *
 * Return: @mas->last cast to unsigned long.
 */
static inline unsigned long mas_last_ulong(const struct ma_state *mas)
{
#ifndef CONFIG_64BIT
	WARN_ON_ONCE(mas->last > ULONG_MAX);
#endif
	return (unsigned long)mas->last;
}

static inline bool mt_external_lock(const struct maple_tree *mt)
{
	return (mt->ma_flags & MT_FLAGS_LOCK_MASK) == MT_FLAGS_LOCK_EXTERN;
}

/**
 * mt_init_flags() - Initialise an empty maple tree with flags.
 * @mt: Maple Tree
 * @flags: maple tree flags.
 *
 * If you need to initialise a Maple Tree with special flags (eg, an
 * allocation tree), use this function.
 *
 * Context: Any context.
 */
static inline void mt_init_flags(struct maple_tree *mt, unsigned int flags)
{
	/* A node holds gaps or marks, not both: the tree gets neither */
	if (WARN_ON_ONCE((flags & MT_FLAGS_SECONDARY_STORAGE) ==
			 MT_FLAGS_SECONDARY_STORAGE))
		flags &= ~MT_FLAGS_SECONDARY_STORAGE;

	mt->ma_flags = flags;
	if (!mt_external_lock(mt))
		spin_lock_init(&mt->ma_lock);
	rcu_assign_pointer(mt->ma_root, NULL);
}

/**
 * mt_init() - Initialise an empty maple tree.
 * @mt: Maple Tree
 *
 * An empty Maple Tree.
 *
 * Context: Any context.
 */
static inline void mt_init(struct maple_tree *mt)
{
	mt_init_flags(mt, 0);
}

static inline bool mt_in_rcu(struct maple_tree *mt)
{
	return mt->ma_flags & MT_FLAGS_USE_RCU;
}

static inline bool mt_has_marks(struct maple_tree *mt)
{
	return mt->ma_flags & MT_FLAGS_MARKS;
}

static inline bool mt_has_secondary_storage(struct maple_tree *mt)
{
	return mt->ma_flags & MT_FLAGS_SECONDARY_STORAGE;
}

/* The type bits the tree adds to its nodes' base types. */
static inline unsigned char mt_tree_type(const struct maple_tree *mt)
{
	return (mt->ma_flags >> MT_FLAGS_TYPE_SHIFT) &
	       (MAPLE_TYPE_ALLOC | MAPLE_TYPE_MARKS);
}

/**
 * mt_clear_in_rcu() - Switch the tree to non-RCU mode.
 * @mt: The Maple Tree
 */
static inline void mt_clear_in_rcu(struct maple_tree *mt)
{
	if (!mt_in_rcu(mt))
		return;

	if (mt_external_lock(mt)) {
		WARN_ON(!mt_lock_is_held(mt));
		mt->ma_flags &= ~MT_FLAGS_USE_RCU;
	} else {
		mtree_lock(mt);
		mt->ma_flags &= ~MT_FLAGS_USE_RCU;
		mtree_unlock(mt);
	}
}

/**
 * mt_set_in_rcu() - Switch the tree to RCU safe mode.
 * @mt: The Maple Tree
 */
static inline void mt_set_in_rcu(struct maple_tree *mt)
{
	if (mt_in_rcu(mt))
		return;

	if (mt_external_lock(mt)) {
		WARN_ON(!mt_lock_is_held(mt));
		mt->ma_flags |= MT_FLAGS_USE_RCU;
	} else {
		mtree_lock(mt);
		mt->ma_flags |= MT_FLAGS_USE_RCU;
		mtree_unlock(mt);
	}
}

static inline unsigned char mt_height(const struct maple_tree *mt)
{
	return mt->ma_flags & MT_FLAGS_HEIGHT_MASK;
}

void *mt_find(struct maple_tree *mt, unsigned long *index, unsigned long max);
void *mt_find_after(struct maple_tree *mt, unsigned long *index,
		    unsigned long max);
void *mt_prev(struct maple_tree *mt, unsigned long index,  unsigned long min);
void *mt_next(struct maple_tree *mt, unsigned long index, unsigned long max);
void *mt_find_u64(struct maple_tree *mt, u64 *index, u64 max);
void *mt_find_after_u64(struct maple_tree *mt, u64 *index, u64 max);
void *mt_prev_u64(struct maple_tree *mt, u64 index, u64 min);
void *mt_next_u64(struct maple_tree *mt, u64 index, u64 max);

/**
 * mt_for_each - Iterate over each entry starting at index until max.
 * @__tree: The Maple Tree
 * @__entry: The current entry
 * @__index: The index to start the search from. Subsequently used as iterator.
 * @__max: The maximum limit for @index
 *
 * This iterator skips all entries, which resolve to a NULL pointer,
 * e.g. entries which has been reserved with XA_ZERO_ENTRY.
 */
#define mt_for_each(__tree, __entry, __index, __max) \
	for (__entry = mt_find(__tree, &(__index), __max); \
		__entry; __entry = mt_find_after(__tree, &(__index), __max))

#define mt_for_each_marked(__tree, __entry, __index, __max, __filter) \
	for (__entry = mt_find_marked(__tree, &(__index), __max, __filter); \
		__entry; __entry = mt_find_after_marked(__tree, &(__index), \
					       __max, __filter))

/* As above with a u64 cursor, for the whole index space on 32-bit. */
#define mt_for_each_u64(__tree, __entry, __index, __max) \
	for (__entry = mt_find_u64(__tree, &(__index), __max); \
		__entry; __entry = mt_find_after_u64(__tree, &(__index), __max))

#define mt_for_each_marked_u64(__tree, __entry, __index, __max, __filter) \
	for (__entry = mt_find_marked_u64(__tree, &(__index), __max, __filter); \
		__entry; __entry = mt_find_after_marked_u64(__tree, &(__index), \
						   __max, __filter))

#endif /*_LINUX_MAPLE_TREE_H */
