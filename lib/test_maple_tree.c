// SPDX-License-Identifier: GPL-2.0+
/*
 * test_maple_tree.c: Test the maple tree API
 * Copyright (c) 2018-2022 Oracle Corporation
 * Author: Liam R. Howlett <liam@infradead.org>
 *
 * Any tests that only require the interface of the tree.
 */

#include <linux/maple_tree.h>
#include <linux/module.h>
#include <linux/rwsem.h>

#define MTREE_ALLOC_MAX 0x2000000000000Ul
#define CONFIG_MAPLE_SEARCH
#define MAPLE_32BIT (MAPLE_NODE_SLOTS > 31)

#ifndef CONFIG_DEBUG_MAPLE_TREE
#define mt_dump(mt, fmt)		do {} while (0)
#define mt_validate(mt)			do {} while (0)
#define mt_cache_shrink()		do {} while (0)
#define mas_dump(mas)			do {} while (0)
#define mas_wr_dump(mas)		do {} while (0)
atomic_t maple_tree_tests_run;
atomic_t maple_tree_tests_passed;
#undef MT_BUG_ON

#define MT_BUG_ON(__tree, __x) do {					\
	atomic_inc(&maple_tree_tests_run);				\
	if (__x) {							\
		pr_info("BUG at %s:%d (%u)\n",				\
		__func__, __LINE__, __x);				\
		pr_info("Pass: %u Run:%u\n",				\
			atomic_read(&maple_tree_tests_passed),		\
			atomic_read(&maple_tree_tests_run));		\
	} else {							\
		atomic_inc(&maple_tree_tests_passed);			\
	}								\
} while (0)
#endif

/* #define BENCH_SLOT_STORE */
/* #define BENCH_NODE_STORE */
/* #define BENCH_AWALK */
/* #define BENCH_AWALK_VMA */
/* #define BENCH_WALK */
/* #define BENCH_LOAD */
/* #define BENCH_MT_FOR_EACH */
/* #define BENCH_FORK */
/* #define BENCH_MAS_FOR_EACH */
/* #define BENCH_MAS_PREV */
/* #define BENCH_MAS_FIND_MARKED */

#ifdef __KERNEL__
#define mt_set_non_kernel(x)		do {} while (0)
#define mt_zero_nr_tallocated(x)	do {} while (0)
#else
#define cond_resched()			do {} while (0)
#endif

#define mas_is_ptr(x)		((x)->status == ma_root)
#define mas_is_start(x)		((x)->status == ma_start)
#define mas_set_err(x, err)	do {					\
		struct ma_state *__mas = (x);				\
		__mas->node = MA_ERROR(err);				\
		__mas->status = ma_error;				\
	} while (0)
#define mas_is_none(x)		((x)->status == ma_none)
#define mas_is_overflow(x)	((x)->status == ma_overflow)
#define mas_is_underflow(x)	((x)->status == ma_underflow)

/*
 * Entries wider than 4G: a node above UINT_MAX is 64-bit only when it spans
 * more than that, so the shapes tested there keep their width.
 */
static inline unsigned long wide(unsigned long x)
{
#ifdef CONFIG_64BIT
	return x << 33;
#else
	return x;
#endif
}

static int __init mtree_insert_index(struct maple_tree *mt,
				     unsigned long index, gfp_t gfp)
{
	return mtree_insert(mt, index, xa_mk_value(index & LONG_MAX), gfp);
}

static void __init mtree_erase_index(struct maple_tree *mt, unsigned long index)
{
	MT_BUG_ON(mt, mtree_erase(mt, index) != xa_mk_value(index & LONG_MAX));
	MT_BUG_ON(mt, mtree_load(mt, index) != NULL);
}

static int __init mtree_test_insert(struct maple_tree *mt, unsigned long index,
				void *ptr)
{
	return mtree_insert(mt, index, ptr, GFP_KERNEL);
}

static int __init mtree_test_store_range(struct maple_tree *mt,
			unsigned long start, unsigned long end, void *ptr)
{
	return mtree_store_range(mt, start, end, ptr, GFP_KERNEL);
}

static int __init mtree_test_store(struct maple_tree *mt, unsigned long start,
				void *ptr)
{
	return mtree_test_store_range(mt, start, start, ptr);
}

static int __init mtree_test_insert_range(struct maple_tree *mt,
			unsigned long start, unsigned long end, void *ptr)
{
	return mtree_insert_range(mt, start, end, ptr, GFP_KERNEL);
}

static void __init *mtree_test_load(struct maple_tree *mt, unsigned long index)
{
	return mtree_load(mt, index);
}

static void __init *mtree_test_erase(struct maple_tree *mt, unsigned long index)
{
	return mtree_erase(mt, index);
}

#if defined(CONFIG_64BIT)
static noinline void __init check_mtree_alloc_range(struct maple_tree *mt,
		unsigned long start, unsigned long end, unsigned long size,
		unsigned long expected, int eret, void *ptr)
{

	unsigned long result = expected + 1;
	int ret;

	ret = mtree_alloc_range(mt, &result, ptr, size, start, end,
			GFP_KERNEL);
	MT_BUG_ON(mt, ret != eret);
	if (ret)
		return;

	MT_BUG_ON(mt, result != expected);
}

static noinline void __init check_mtree_alloc_rrange(struct maple_tree *mt,
		unsigned long start, unsigned long end, unsigned long size,
		unsigned long expected, int eret, void *ptr)
{

	unsigned long result = expected + 1;
	int ret;

	ret = mtree_alloc_rrange(mt, &result, ptr, size, start, end,
			GFP_KERNEL);
	MT_BUG_ON(mt, ret != eret);
	if (ret)
		return;

	MT_BUG_ON(mt, result != expected);
}
#endif

static noinline void __init check_load(struct maple_tree *mt,
				       unsigned long index, void *ptr)
{
	void *ret = mtree_test_load(mt, index);

	if (ret != ptr)
		pr_err("Load %lu returned %p expect %p\n", index, ret, ptr);
	MT_BUG_ON(mt, ret != ptr);
}

/* Every index of a range up to 1024 wide loads @ptr; a wider one is sampled. */
static noinline void __init check_loads(struct maple_tree *mt,
		unsigned long start, unsigned long end, void *ptr)
{
	unsigned long step = (end - start) / 1024 + 1;
	unsigned long i;

	for (i = start; end - i >= step; i += step)
		check_load(mt, i, ptr);
	check_load(mt, end, ptr);
}

static noinline void __init check_store_range(struct maple_tree *mt,
		unsigned long start, unsigned long end, void *ptr, int expected)
{
	int ret = -EINVAL;

	ret = mtree_test_store_range(mt, start, end, ptr);
	MT_BUG_ON(mt, ret != expected);

	if (ret)
		return;

	check_loads(mt, start, end, ptr);
}

static noinline void __init check_insert_range(struct maple_tree *mt,
		unsigned long start, unsigned long end, void *ptr, int expected)
{
	int ret = -EINVAL;

	ret = mtree_test_insert_range(mt, start, end, ptr);
	MT_BUG_ON(mt, ret != expected);

	if (ret)
		return;

	check_loads(mt, start, end, ptr);
}

static noinline void __init check_insert(struct maple_tree *mt,
					 unsigned long index, void *ptr)
{
	int ret = -EINVAL;

	ret = mtree_test_insert(mt, index, ptr);
	MT_BUG_ON(mt, ret != 0);
}

static noinline void __init check_dup_insert(struct maple_tree *mt,
				      unsigned long index, void *ptr)
{
	int ret = -EINVAL;

	ret = mtree_test_insert(mt, index, ptr);
	MT_BUG_ON(mt, ret != -EEXIST);
}

static noinline void __init check_index_load(struct maple_tree *mt,
					     unsigned long index)
{
	return check_load(mt, index, xa_mk_value(index & LONG_MAX));
}

static inline __init int not_empty(struct maple_node *node)
{
	int i;

	if (node->parent)
		return 1;

	for (i = 0; i < ARRAY_SIZE(node->slot); i++)
		if (node->slot[i])
			return 1;

	return 0;
}

static noinline void __init check_rev_seq(struct maple_tree *mt,
					  unsigned long max, bool verbose)
{
	unsigned long i = max, j;

	MT_BUG_ON(mt, !mtree_empty(mt));

	mt_zero_nr_tallocated();
	while (i) {
		MT_BUG_ON(mt, mtree_insert_index(mt, i, GFP_KERNEL));
		for (j = i; j <= max; j++)
			check_index_load(mt, j);

		check_load(mt, i - 1, NULL);
		mt_set_in_rcu(mt);
		MT_BUG_ON(mt, !mt_height(mt));
		mt_clear_in_rcu(mt);
		MT_BUG_ON(mt, !mt_height(mt));
		i--;
	}
	check_load(mt, max + 1, NULL);

#ifndef __KERNEL__
	if (verbose) {
		rcu_barrier();
		mt_dump(mt, mt_dump_dec);
		pr_info(" %s test of 0-%lu %luK in %d active (%d total)\n",
			__func__, max, mt_get_alloc_size()/1024, mt_nr_allocated(),
			mt_nr_tallocated());
	}
#endif
}

static noinline void __init check_seq(struct maple_tree *mt, unsigned long max,
		bool verbose)
{
	unsigned long i, j;

	MT_BUG_ON(mt, !mtree_empty(mt));

	mt_zero_nr_tallocated();
	for (i = 0; i <= max; i++) {
		MT_BUG_ON(mt, mtree_insert_index(mt, i, GFP_KERNEL));
		for (j = 0; j <= i; j++)
			check_index_load(mt, j);

		if (i)
			MT_BUG_ON(mt, !mt_height(mt));
		check_load(mt, i + 1, NULL);
	}

#ifndef __KERNEL__
	if (verbose) {
		rcu_barrier();
		mt_dump(mt, mt_dump_dec);
		pr_info(" seq test of 0-%lu %luK in %d active (%d total)\n",
			max, mt_get_alloc_size()/1024, mt_nr_allocated(),
			mt_nr_tallocated());
	}
#endif
}

static noinline void __init check_lb_not_empty(struct maple_tree *mt)
{
	unsigned long i, j;
	unsigned long huge = 4000UL * 1000 * 1000;

	i = huge;
	while (i > 4096) {
		check_insert(mt, i, (void *) i);
		for (j = huge; j >= i; j /= 2) {
			check_load(mt, j-1, NULL);
			check_load(mt, j, (void *) j);
			check_load(mt, j+1, NULL);
		}
		i /= 2;
	}
	mtree_destroy(mt);
}

static noinline void __init check_lower_bound_split(struct maple_tree *mt)
{
	MT_BUG_ON(mt, !mtree_empty(mt));
	check_lb_not_empty(mt);
}

static noinline void __init check_upper_bound_split(struct maple_tree *mt)
{
	unsigned long i, j;
	unsigned long huge;

	MT_BUG_ON(mt, !mtree_empty(mt));

	if (MAPLE_32BIT)
		huge = 2147483647UL;
	else
		huge = 4000UL * 1000 * 1000;

	i = 4096;
	while (i < huge) {
		check_insert(mt, i, (void *) i);
		for (j = i; j >= huge; j *= 2) {
			check_load(mt, j-1, NULL);
			check_load(mt, j, (void *) j);
			check_load(mt, j+1, NULL);
		}
		i *= 2;
	}
	mtree_destroy(mt);
}

static noinline void __init check_mid_split(struct maple_tree *mt)
{
	unsigned long huge = 8000UL * 1000 * 1000;

	check_insert(mt, huge, (void *) huge);
	check_insert(mt, 0, xa_mk_value(0));
	check_lb_not_empty(mt);
}

static noinline void __init check_rev_find(struct maple_tree *mt)
{
	int i, nr_entries = 200;
	void *val;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i <= nr_entries; i++)
		mtree_store_range(mt, i*10, i*10 + 5,
				  xa_mk_value(i), GFP_KERNEL);

	rcu_read_lock();
	mas_set(&mas, 1000);
	val = mas_find_rev(&mas, 1000);
	MT_BUG_ON(mt, val != xa_mk_value(100));
	val = mas_find_rev(&mas, 1000);
	MT_BUG_ON(mt, val != NULL);

	mas_set(&mas, 999);
	val = mas_find_rev(&mas, 997);
	MT_BUG_ON(mt, val != NULL);

	mas_set(&mas, 1000);
	val = mas_find_rev(&mas, 900);
	MT_BUG_ON(mt, val != xa_mk_value(100));
	val = mas_find_rev(&mas, 900);
	MT_BUG_ON(mt, val != xa_mk_value(99));

	mas_set(&mas, 20);
	val = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, val != xa_mk_value(2));
	val = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, val != xa_mk_value(1));
	val = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, val != xa_mk_value(0));
	val = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, val != NULL);
	rcu_read_unlock();
}

static noinline void __init check_find(struct maple_tree *mt)
{
	unsigned long val = 0;
	unsigned long count;
	unsigned long max;
	unsigned long top;
	unsigned long last = 0, index = 0;
	void *entry, *entry2;

	MA_STATE(mas, mt, 0, 0);

	/* Insert 0. */
	MT_BUG_ON(mt, mtree_insert_index(mt, val++, GFP_KERNEL));

#if defined(CONFIG_64BIT)
	top = 4398046511104UL;
#else
	top = ULONG_MAX;
#endif

	if (MAPLE_32BIT) {
		count = 15;
	} else {
		count = 20;
	}

	for (int i = 0; i <= count; i++) {
		if (val != 64)
			MT_BUG_ON(mt, mtree_insert_index(mt, val, GFP_KERNEL));
		else
			MT_BUG_ON(mt, mtree_insert(mt, val,
				XA_ZERO_ENTRY, GFP_KERNEL));

		val <<= 2;
	}

	val = 0;
	mas_set(&mas, val);
	mas_lock(&mas);
	while ((entry = mas_find(&mas, 268435456)) != NULL) {
		if (val != 64)
			MT_BUG_ON(mt, xa_mk_value(val) != entry);
		else
			MT_BUG_ON(mt, entry != XA_ZERO_ENTRY);

		val <<= 2;
		/* For zero check. */
		if (!val)
			val = 1;
	}
	mas_unlock(&mas);

	val = 0;
	mas_set(&mas, val);
	mas_lock(&mas);
	mas_for_each(&mas, entry, ULONG_MAX) {
		if (val != 64)
			MT_BUG_ON(mt, xa_mk_value(val) != entry);
		else
			MT_BUG_ON(mt, entry != XA_ZERO_ENTRY);
		val <<= 2;
		/* For zero check. */
		if (!val)
			val = 1;
	}
	mas_unlock(&mas);

	/* Test mas_pause */
	val = 0;
	mas_set(&mas, val);
	mas_lock(&mas);
	mas_for_each(&mas, entry, ULONG_MAX) {
		if (val != 64)
			MT_BUG_ON(mt, xa_mk_value(val) != entry);
		else
			MT_BUG_ON(mt, entry != XA_ZERO_ENTRY);
		val <<= 2;
		/* For zero check. */
		if (!val)
			val = 1;

		mas_pause(&mas);
		mas_unlock(&mas);
		mas_lock(&mas);
	}
	mas_unlock(&mas);

	val = 0;
	max = 300; /* A value big enough to include XA_ZERO_ENTRY at 64. */
	mt_for_each(mt, entry, index, max) {
		MT_BUG_ON(mt, xa_mk_value(val) != entry);
		val <<= 2;
		if (val == 64) /* Skip zero entry. */
			val <<= 2;
		/* For zero check. */
		if (!val)
			val = 1;
	}

	val = 0;
	max = 0;
	index = 0;
	MT_BUG_ON(mt, mtree_insert_index(mt, ULONG_MAX, GFP_KERNEL));
	mt_for_each(mt, entry, index, ULONG_MAX) {
		if (val == top)
			MT_BUG_ON(mt, entry != xa_mk_value(LONG_MAX));
		else
			MT_BUG_ON(mt, xa_mk_value(val) != entry);

		/* Workaround for 32bit */
		if ((val << 2) < val)
			val = ULONG_MAX;
		else
			val <<= 2;

		if (val == 64) /* Skip zero entry. */
			val <<= 2;
		/* For zero check. */
		if (!val)
			val = 1;
		max++;
		MT_BUG_ON(mt, max > 25);
	}
	mtree_erase_index(mt, ULONG_MAX);

	mas_reset(&mas);
	index = 17;
	entry = mt_find(mt, &index, 512);
	MT_BUG_ON(mt, xa_mk_value(256) != entry);

	mas_reset(&mas);
	index = 17;
	entry = mt_find(mt, &index, 20);
	MT_BUG_ON(mt, entry != NULL);

	/* Range check.. */
	/* Insert ULONG_MAX */
	MT_BUG_ON(mt, mtree_insert_index(mt, ULONG_MAX, GFP_KERNEL));

	val = 0;
	mas_set(&mas, 0);
	mas_lock(&mas);
	mas_for_each(&mas, entry, ULONG_MAX) {
		if (val == 64)
			MT_BUG_ON(mt, entry != XA_ZERO_ENTRY);
		else if (val == top)
			MT_BUG_ON(mt, entry != xa_mk_value(LONG_MAX));
		else
			MT_BUG_ON(mt, xa_mk_value(val) != entry);

		/* Workaround for 32bit */
		if ((val << 2) < val)
			val = ULONG_MAX;
		else
			val <<= 2;

		/* For zero check. */
		if (!val)
			val = 1;
		mas_pause(&mas);
		mas_unlock(&mas);
		mas_lock(&mas);
	}
	mas_unlock(&mas);

	mas_set(&mas, 1048576);
	mas_lock(&mas);
	entry = mas_find(&mas, 1048576);
	mas_unlock(&mas);
	MT_BUG_ON(mas.tree, entry == NULL);

	/*
	 * Find last value.
	 * 1. get the expected value, leveraging the existence of an end entry
	 * 2. delete end entry
	 * 3. find the last value but searching for ULONG_MAX and then using
	 * prev
	 */
	/* First, get the expected result. */
	mas_lock(&mas);
	mas_reset(&mas);
	mas.index = ULONG_MAX; /* start at max.. */
	entry = mas_find(&mas, ULONG_MAX);
	entry = mas_prev(&mas, 0);
	index = mas.index;
	last = mas.last;

	/* Erase the last entry. */
	mas_reset(&mas);
	mas.index = ULONG_MAX;
	mas.last = ULONG_MAX;
	mas_erase(&mas);

	/* Get the previous value from MAS_START */
	mas_reset(&mas);
	entry2 = mas_prev(&mas, 0);

	/* Check results. */
	MT_BUG_ON(mt, entry != entry2);
	MT_BUG_ON(mt, index != mas.index);
	MT_BUG_ON(mt, last != mas.last);

	mas.status = ma_none;
	mas.index = ULONG_MAX;
	mas.last = ULONG_MAX;
	entry2 = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != entry2);

	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_prev(&mas, 0) != NULL);

	mas_unlock(&mas);
	mtree_destroy(mt);
}

static noinline void __init check_find_2(struct maple_tree *mt)
{
	unsigned long i, j;
	void *entry;

	MA_STATE(mas, mt, 0, 0);
	rcu_read_lock();
	mas_for_each(&mas, entry, ULONG_MAX)
		MT_BUG_ON(mt, true);
	rcu_read_unlock();

	for (i = 0; i < 256; i++) {
		mtree_insert_index(mt, i, GFP_KERNEL);
		j = 0;
		mas_set(&mas, 0);
		rcu_read_lock();
		mas_for_each(&mas, entry, ULONG_MAX) {
			MT_BUG_ON(mt, entry != xa_mk_value(j));
			j++;
		}
		rcu_read_unlock();
		MT_BUG_ON(mt, j != i + 1);
	}

	for (i = 0; i < 256; i++) {
		mtree_erase_index(mt, i);
		j = i + 1;
		mas_set(&mas, 0);
		rcu_read_lock();
		mas_for_each(&mas, entry, ULONG_MAX) {
			if (xa_is_zero(entry))
				continue;

			MT_BUG_ON(mt, entry != xa_mk_value(j));
			j++;
		}
		rcu_read_unlock();
		MT_BUG_ON(mt, j != 256);
	}

	/*MT_BUG_ON(mt, !mtree_empty(mt)); */
}

#if defined(CONFIG_64BIT)
static noinline void __init check_alloc_rev_range(struct maple_tree *mt)
{
	/*
	 * Generated by:
	 * cat /proc/self/maps | awk '{print $1}'|
	 * awk -F "-" '{printf "0x%s, 0x%s, ", $1, $2}'
	 */

	static const unsigned long range[] = {
	/*      Inclusive     , Exclusive. */
		0x565234af2000, 0x565234af4000,
		0x565234af4000, 0x565234af9000,
		0x565234af9000, 0x565234afb000,
		0x565234afc000, 0x565234afd000,
		0x565234afd000, 0x565234afe000,
		0x565235def000, 0x565235e10000,
		0x7f36d4bfd000, 0x7f36d4ee2000,
		0x7f36d4ee2000, 0x7f36d4f04000,
		0x7f36d4f04000, 0x7f36d504c000,
		0x7f36d504c000, 0x7f36d5098000,
		0x7f36d5098000, 0x7f36d5099000,
		0x7f36d5099000, 0x7f36d509d000,
		0x7f36d509d000, 0x7f36d509f000,
		0x7f36d509f000, 0x7f36d50a5000,
		0x7f36d50b9000, 0x7f36d50db000,
		0x7f36d50db000, 0x7f36d50dc000,
		0x7f36d50dc000, 0x7f36d50fa000,
		0x7f36d50fa000, 0x7f36d5102000,
		0x7f36d5102000, 0x7f36d5103000,
		0x7f36d5103000, 0x7f36d5104000,
		0x7f36d5104000, 0x7f36d5105000,
		0x7fff5876b000, 0x7fff5878d000,
		0x7fff5878e000, 0x7fff58791000,
		0x7fff58791000, 0x7fff58793000,
	};

	static const unsigned long holes[] = {
		/*
		 * Note: start of hole is INCLUSIVE
		 *        end of hole is EXCLUSIVE
		 *        (opposite of the above table.)
		 * Start of hole, end of hole,  size of hole (+1)
		 */
		0x565234afb000, 0x565234afc000, 0x1000,
		0x565234afe000, 0x565235def000, 0x12F1000,
		0x565235e10000, 0x7f36d4bfd000, 0x28E49EDED000,
	};

	/*
	 * req_range consists of 4 values.
	 * 1. min index
	 * 2. max index
	 * 3. size
	 * 4. number that should be returned.
	 * 5. return value
	 */
	static const unsigned long req_range[] = {
		0x565234af9000, /* Min */
		0x7fff58791000, /* Max */
		0x1000,         /* Size */
		0x7fff5878d << 12,  /* First rev hole of size 0x1000 */
		0,              /* Return value success. */

		0x0,            /* Min */
		0x565234AF0 << 12,    /* Max */
		0x3000,         /* Size */
		0x565234AEE << 12,  /* max - 3. */
		0,              /* Return value success. */

		0x0,            /* Min */
		-1,             /* Max */
		0x1000,         /* Size */
		562949953421311 << 12,/* First rev hole of size 0x1000 */
		0,              /* Return value success. */

		0x0,            /* Min */
		0x7F36D5109 << 12,    /* Max */
		0x4000,         /* Size */
		0x7F36D5106 << 12,    /* First rev hole of size 0x4000 */
		0,              /* Return value success. */

		/* Ascend test. */
		0x0,
		34148798628 << 12,
		19 << 12,
		34148797418 << 12,
		0x0,

		/* Too big test. */
		0x0,
		18446744073709551615UL,
		562915594369134UL << 12,
		0x0,
		-EBUSY,

		/* Single space test. */
		34148798725 << 12,
		34148798725 << 12,
		1 << 12,
		34148798725 << 12,
		0,
	};

	int i, range_count = ARRAY_SIZE(range);
	int req_range_count = ARRAY_SIZE(req_range);
	unsigned long min = 0;

	MA_STATE(mas, mt, 0, 0);

	mtree_store_range(mt, MTREE_ALLOC_MAX, ULONG_MAX, XA_ZERO_ENTRY,
			  GFP_KERNEL);
#define DEBUG_REV_RANGE 0
	for (i = 0; i < range_count; i += 2) {
		/* Inclusive, Inclusive (with the -1) */

#if DEBUG_REV_RANGE
		pr_debug("\t%s: Insert %lu-%lu\n", __func__, range[i] >> 12,
				(range[i + 1] >> 12) - 1);
#endif
		check_insert_range(mt, range[i] >> 12, (range[i + 1] >> 12) - 1,
				xa_mk_value(range[i] >> 12), 0);
		mt_validate(mt);
	}

	mas_lock(&mas);
	for (i = 0; i < ARRAY_SIZE(holes); i += 3) {
#if DEBUG_REV_RANGE
		pr_debug("Search from %lu-%lu for gap %lu should be at %lu\n",
				min, holes[i+1]>>12, holes[i+2]>>12,
				holes[i] >> 12);
#endif
		MT_BUG_ON(mt, mas_empty_area_rev(&mas, min,
					holes[i+1] >> 12,
					holes[i+2] >> 12));
#if DEBUG_REV_RANGE
		pr_debug("Found %llu %llu\n", mas.index, mas.last);
		pr_debug("gap %lu %lu\n", (holes[i] >> 12),
				(holes[i+1] >> 12));
#endif
		MT_BUG_ON(mt, mas.last + 1 != (holes[i+1] >> 12));
		MT_BUG_ON(mt, mas.index != (holes[i+1] >> 12) - (holes[i+2] >> 12));
		min = holes[i+1] >> 12;
		mas_reset(&mas);
	}

	mas_unlock(&mas);
	for (i = 0; i < req_range_count; i += 5) {
#if DEBUG_REV_RANGE
		pr_debug("\tReverse request %d between %lu-%lu size %lu, should get %lu\n",
				i, req_range[i] >> 12,
				(req_range[i + 1] >> 12),
				req_range[i+2] >> 12,
				req_range[i+3] >> 12);
#endif
		check_mtree_alloc_rrange(mt,
				req_range[i]   >> 12, /* start */
				req_range[i+1] >> 12, /* end */
				req_range[i+2] >> 12, /* size */
				req_range[i+3] >> 12, /* expected address */
				req_range[i+4],       /* expected return */
				xa_mk_value(req_range[i] >> 12)); /* pointer */
		mt_validate(mt);
	}

	mt_set_non_kernel(1);
	mtree_erase(mt, 34148798727); /* create a deleted range. */
	mtree_erase(mt, 34148798725);
	check_mtree_alloc_rrange(mt, 0, 34359052173, 210253414,
			34148798725, 0, mt);

	mtree_destroy(mt);
}

static noinline void __init check_alloc_range(struct maple_tree *mt)
{
	/*
	 * Generated by:
	 * cat /proc/self/maps|awk '{print $1}'|
	 * awk -F "-" '{printf "0x%s, 0x%s, ", $1, $2}'
	 */

	static const unsigned long range[] = {
	/*      Inclusive     , Exclusive. */
		0x565234af2000, 0x565234af4000,
		0x565234af4000, 0x565234af9000,
		0x565234af9000, 0x565234afb000,
		0x565234afc000, 0x565234afd000,
		0x565234afd000, 0x565234afe000,
		0x565235def000, 0x565235e10000,
		0x7f36d4bfd000, 0x7f36d4ee2000,
		0x7f36d4ee2000, 0x7f36d4f04000,
		0x7f36d4f04000, 0x7f36d504c000,
		0x7f36d504c000, 0x7f36d5098000,
		0x7f36d5098000, 0x7f36d5099000,
		0x7f36d5099000, 0x7f36d509d000,
		0x7f36d509d000, 0x7f36d509f000,
		0x7f36d509f000, 0x7f36d50a5000,
		0x7f36d50b9000, 0x7f36d50db000,
		0x7f36d50db000, 0x7f36d50dc000,
		0x7f36d50dc000, 0x7f36d50fa000,
		0x7f36d50fa000, 0x7f36d5102000,
		0x7f36d5102000, 0x7f36d5103000,
		0x7f36d5103000, 0x7f36d5104000,
		0x7f36d5104000, 0x7f36d5105000,
		0x7fff5876b000, 0x7fff5878d000,
		0x7fff5878e000, 0x7fff58791000,
		0x7fff58791000, 0x7fff58793000,
	};
	static const unsigned long holes[] = {
		/* Start of hole, end of hole,  size of hole (+1) */
		0x565234afb000, 0x565234afc000, 0x1000,
		0x565234afe000, 0x565235def000, 0x12F1000,
		0x565235e10000, 0x7f36d4bfd000, 0x28E49EDED000,
	};

	/*
	 * req_range consists of 4 values.
	 * 1. min index
	 * 2. max index
	 * 3. size
	 * 4. number that should be returned.
	 * 5. return value
	 */
	static const unsigned long req_range[] = {
		0x565234af9000, /* Min */
		0x7fff58791000, /* Max */
		0x1000,         /* Size */
		0x565234afb000, /* First hole in our data of size 1000. */
		0,              /* Return value success. */

		0x0,            /* Min */
		0x7fff58791000, /* Max */
		0x1F00,         /* Size */
		0x0,            /* First hole in our data of size 2000. */
		0,              /* Return value success. */

		/* Test ascend. */
		34148797436 << 12, /* Min */
		0x7fff587AF000,    /* Max */
		0x3000,         /* Size */
		34148798629 << 12,             /* Expected location */
		0,              /* Return value success. */

		/* Test failing. */
		34148798623 << 12,  /* Min */
		34148798683 << 12,  /* Max */
		0x15000,            /* Size */
		0,             /* Expected location */
		-EBUSY,              /* Return value failed. */

		/* Test filling entire gap. */
		34148798623 << 12,  /* Min */
		0x7fff587AF000,    /* Max */
		0x10000,           /* Size */
		34148798632 << 12,             /* Expected location */
		0,              /* Return value success. */

		/* Test walking off the end of root. */
		0,                  /* Min */
		-1,                 /* Max */
		-1,                 /* Size */
		0,                  /* Expected location */
		-EBUSY,             /* Return value failure. */

		/* Test looking for too large a hole across entire range. */
		0,                  /* Min */
		-1,                 /* Max */
		4503599618982063UL << 12,  /* Size */
		34359052178 << 12,  /* Expected location */
		-EBUSY,             /* Return failure. */

		/* Test a single entry */
		34148798648 << 12,		/* Min */
		34148798648 << 12,		/* Max */
		4096,			/* Size of 1 */
		34148798648 << 12,	/* Location is the same as min/max */
		0,			/* Success */
	};
	int i, range_count = ARRAY_SIZE(range);
	int req_range_count = ARRAY_SIZE(req_range);
	unsigned long min = 0x565234af2000;
	MA_STATE(mas, mt, 0, 0);

	mtree_store_range(mt, MTREE_ALLOC_MAX, ULONG_MAX, XA_ZERO_ENTRY,
			  GFP_KERNEL);
	for (i = 0; i < range_count; i += 2) {
#define DEBUG_ALLOC_RANGE 0
#if DEBUG_ALLOC_RANGE
		pr_debug("\tInsert %lu-%lu\n", range[i] >> 12,
			 (range[i + 1] >> 12) - 1);
		mt_dump(mt, mt_dump_hex);
#endif
		check_insert_range(mt, range[i] >> 12, (range[i + 1] >> 12) - 1,
				xa_mk_value(range[i] >> 12), 0);
		mt_validate(mt);
	}

	mas_lock(&mas);
	for (i = 0; i < ARRAY_SIZE(holes); i += 3) {

#if DEBUG_ALLOC_RANGE
		pr_debug("\tGet empty %lu-%lu size %lu (%lx-%lx)\n", min >> 12,
			holes[i+1] >> 12, holes[i+2] >> 12,
			min, holes[i+1]);
#endif
		MT_BUG_ON(mt, mas_empty_area(&mas, min >> 12,
					holes[i+1] >> 12,
					holes[i+2] >> 12));
		MT_BUG_ON(mt, mas.index != holes[i] >> 12);
		min = holes[i+1];
		mas_reset(&mas);
	}
	mas_unlock(&mas);
	for (i = 0; i < req_range_count; i += 5) {
#if DEBUG_ALLOC_RANGE
		pr_debug("\tTest %d: %lu-%lu size %lu expected %lu (%lu-%lu)\n",
			 i/5, req_range[i]   >> 12, req_range[i + 1]   >> 12,
			 req_range[i + 2]   >> 12, req_range[i + 3]   >> 12,
			 req_range[i], req_range[i+1]);
#endif
		check_mtree_alloc_range(mt,
				req_range[i]   >> 12, /* start */
				req_range[i+1] >> 12, /* end */
				req_range[i+2] >> 12, /* size */
				req_range[i+3] >> 12, /* expected address */
				req_range[i+4],       /* expected return */
				xa_mk_value(req_range[i] >> 12)); /* pointer */
		mt_validate(mt);
#if DEBUG_ALLOC_RANGE
		mt_dump(mt, mt_dump_hex);
#endif
	}

	mtree_destroy(mt);
}
#endif

static noinline void __init check_ranges(struct maple_tree *mt)
{
	int i, val, val2;
	unsigned long base = MAPLE_32BIT ? 0 : (1UL + UINT_MAX);
	static const unsigned long r[] = {
		10, 15,
		20, 25,
		17, 22, /* Overlaps previous range. */
		9, 1000, /* Huge. */
		100, 200,
		45, 168,
		118, 128,
			};

	MT_BUG_ON(mt, !mtree_empty(mt));
	check_insert_range(mt, r[0], r[1], xa_mk_value(r[0]), 0);
	check_insert_range(mt, r[2], r[3], xa_mk_value(r[2]), 0);
	check_insert_range(mt, r[4], r[5], xa_mk_value(r[4]), -EEXIST);
	MT_BUG_ON(mt, !mt_height(mt));
	/* Store */
	check_store_range(mt, r[4], r[5], xa_mk_value(r[4]), 0);
	check_store_range(mt, r[6], r[7], xa_mk_value(r[6]), 0);
	check_store_range(mt, r[8], r[9], xa_mk_value(r[8]), 0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);
	MT_BUG_ON(mt, mt_height(mt));

	check_seq(mt, 50, false);
	mt_set_non_kernel(4);
	check_store_range(mt, 5, 47,  xa_mk_value(47), 0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	/* Create tree of 1-100 */
	check_seq(mt, 100, false);
	/* Store 45-168 */
	mt_set_non_kernel(10);
	check_store_range(mt, r[10], r[11], xa_mk_value(r[10]), 0);
	MT_BUG_ON(mt, !mt_height(mt));
	mt_validate(mt);
	mtree_destroy(mt);

	/* Create tree of 1-200 */
	check_seq(mt, 200, false);
	/* Store 45-168 */
	check_store_range(mt, r[10], r[11], xa_mk_value(r[10]), 0);
	MT_BUG_ON(mt, !mt_height(mt));
	mt_validate(mt);
	mtree_destroy(mt);

	check_seq(mt, 30, false);
	check_store_range(mt, 6, 18, xa_mk_value(6), 0);
	MT_BUG_ON(mt, !mt_height(mt));
	mt_validate(mt);
	mtree_destroy(mt);

	/* Overwrite across multiple levels. */
	/* Create tree of 1-400 */
	check_seq(mt, 400, false);
	mt_set_non_kernel(50);
	/* Store 118-128 */
	check_store_range(mt, r[12], r[13], xa_mk_value(r[12]), 0);
	mt_set_non_kernel(50);
	mtree_test_erase(mt, 140);
	mtree_test_erase(mt, 141);
	mtree_test_erase(mt, 142);
	mtree_test_erase(mt, 143);
	mtree_test_erase(mt, 130);
	mtree_test_erase(mt, 131);
	mtree_test_erase(mt, 132);
	mtree_test_erase(mt, 133);
	mtree_test_erase(mt, 134);
	mtree_test_erase(mt, 135);
	check_load(mt, r[12], xa_mk_value(r[12]));
	check_load(mt, r[13], xa_mk_value(r[12]));
	check_load(mt, r[13] - 1, xa_mk_value(r[12]));
	check_load(mt, r[13] + 1, xa_mk_value(r[13] + 1));
	check_load(mt, 135, NULL);
	check_load(mt, 140, NULL);
	mt_validate(mt);
	mt_set_non_kernel(0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	/* Overwrite multiple levels at the end of the tree (slot 7) */
	mt_set_non_kernel(50);
	check_seq(mt, 400, false);
	check_store_range(mt, 353, 361, xa_mk_value(353), 0);
	check_store_range(mt, 347, 352, xa_mk_value(347), 0);

	check_load(mt, 346, xa_mk_value(346));
	for (i = 347; i <= 352; i++)
		check_load(mt, i, xa_mk_value(347));
	for (i = 353; i <= 361; i++)
		check_load(mt, i, xa_mk_value(353));
	check_load(mt, 362, xa_mk_value(362));
	mt_set_non_kernel(0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	mt_set_non_kernel(50);
	check_seq(mt, 400, false);
	check_store_range(mt, 352, 364, NULL, 0);
	check_store_range(mt, 351, 363, xa_mk_value(352), 0);
	check_load(mt, 350, xa_mk_value(350));
	check_load(mt, 351, xa_mk_value(352));
	for (i = 352; i <= 363; i++)
		check_load(mt, i, xa_mk_value(352));
	check_load(mt, 364, NULL);
	check_load(mt, 365, xa_mk_value(365));
	mt_set_non_kernel(0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	mt_set_non_kernel(5);
	check_seq(mt, 400, false);
	check_store_range(mt, 352, 364, NULL, 0);
	check_store_range(mt, 351, 364, xa_mk_value(352), 0);
	check_load(mt, 350, xa_mk_value(350));
	check_load(mt, 351, xa_mk_value(352));
	for (i = 352; i <= 364; i++)
		check_load(mt, i, xa_mk_value(352));
	check_load(mt, 365, xa_mk_value(365));
	mt_set_non_kernel(0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	mt_set_non_kernel(50);
	check_seq(mt, 400, false);
	check_store_range(mt, 362, 367, xa_mk_value(362), 0);
	check_store_range(mt, 353, 361, xa_mk_value(353), 0);
	mt_set_non_kernel(0);
	mt_validate(mt);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);
	/*
	 * Interesting cases:
	 * 1. Overwrite the end of a node and end in the first entry of the next
	 * node.
	 * 2. Split a single range
	 * 3. Overwrite the start of a range
	 * 4. Overwrite the end of a range
	 * 5. Overwrite the entire range
	 * 6. Overwrite a range that causes multiple parent nodes to be
	 * combined
	 * 7. Overwrite a range that causes multiple parent nodes and part of
	 * root to be combined
	 * 8. Overwrite the whole tree
	 * 9. Try to overwrite the zero entry of an alloc tree.
	 * 10. Write a range larger than a nodes current pivot
	 */

	mt_set_non_kernel(50);
	for (i = 0; i <= 500; i++) {
		val = i*5;
		val2 = (i+1)*5;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}
	check_store_range(mt, 2400, 2400, xa_mk_value(2400), 0);
	check_store_range(mt, 2411, 2411, xa_mk_value(2411), 0);
	check_store_range(mt, 2412, 2412, xa_mk_value(2412), 0);
	check_store_range(mt, 2396, 2400, xa_mk_value(4052020), 0);
	check_store_range(mt, 2402, 2402, xa_mk_value(2402), 0);
	mtree_destroy(mt);
	mt_set_non_kernel(0);

	mt_set_non_kernel(50);
	for (i = 0; i <= 500; i++) {
		val = i*5;
		val2 = (i+1)*5;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}
	check_store_range(mt, 2422, 2422, xa_mk_value(2422), 0);
	check_store_range(mt, 2424, 2424, xa_mk_value(2424), 0);
	check_store_range(mt, 2425, 2425, xa_mk_value(2), 0);
	check_store_range(mt, 2460, 2470, NULL, 0);
	check_store_range(mt, 2435, 2460, xa_mk_value(2435), 0);
	check_store_range(mt, 2461, 2470, xa_mk_value(2461), 0);
	mt_set_non_kernel(0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	/* Check in-place modifications */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	/* Append to the start of last range */
	mt_set_non_kernel(50);
	for (i = 0; i <= 500; i++) {
		val = i * 5 + 1;
		val2 = val + 4;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}

	/* Append to the last range without touching any boundaries */
	for (i = 0; i < 10; i++) {
		val = val2 + 5;
		val2 = val + 4;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}

	/* Append to the end of last range */
	val = val2;
	for (i = 0; i < 10; i++) {
		val += 5;
		MT_BUG_ON(mt, mtree_test_store_range(mt, val, ULONG_MAX,
						     xa_mk_value(val)) != 0);
	}

	/* Overwriting the range and over a part of the next range */
	for (i = 10; i < 30; i += 2) {
		val = i * 5 + 1;
		val2 = val + 5;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}

	/* Overwriting a part of the range and over the next range */
	for (i = 50; i < 70; i += 2) {
		val2 = i * 5;
		val = val2 - 5;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}

	/*
	 * Expand the range, only partially overwriting the previous and
	 * next ranges
	 */
	for (i = 100; i < 130; i += 3) {
		val = i * 5 - 5;
		val2 = i * 5 + 1;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}

	/*
	 * Expand the range, only partially overwriting the previous and
	 * next ranges, in RCU mode
	 */
	mt_set_in_rcu(mt);
	for (i = 150; i < 180; i += 3) {
		val = i * 5 - 5;
		val2 = i * 5 + 1;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}

	MT_BUG_ON(mt, !mt_height(mt));
	mt_validate(mt);
	mt_set_non_kernel(0);
	mtree_destroy(mt);

	/* Test rebalance gaps */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mt_set_non_kernel(50);
	for (i = 0; i <= 50; i++) {
		val = i*10;
		val2 = (i+1)*10;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}
	check_store_range(mt, 161, 161, xa_mk_value(161), 0);
	check_store_range(mt, 162, 162, xa_mk_value(162), 0);
	check_store_range(mt, 163, 163, xa_mk_value(163), 0);
	check_store_range(mt, 240, 249, NULL, 0);
	mtree_erase(mt, 200);
	mtree_erase(mt, 210);
	mtree_erase(mt, 220);
	mtree_erase(mt, 230);
	mt_set_non_kernel(0);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	for (i = 0; i <= 500; i++) {
		val = i*10;
		val2 = (i+1)*10;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}
	check_store_range(mt, 4600, 4959, xa_mk_value(1), 0);
	mt_validate(mt);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	for (i = 0; i <= 500; i++) {
		val = i*10;
		val2 = (i+1)*10;
		check_store_range(mt, val, val2, xa_mk_value(val), 0);
	}
	check_store_range(mt, 4811, 4811, xa_mk_value(4811), 0);
	check_store_range(mt, 4812, 4812, xa_mk_value(4812), 0);
	check_store_range(mt, 4861, 4861, xa_mk_value(4861), 0);
	check_store_range(mt, 4862, 4862, xa_mk_value(4862), 0);
	check_store_range(mt, 4842, 4849, NULL, 0);
	mt_validate(mt);
	MT_BUG_ON(mt, !mt_height(mt));
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	for (i = 0; i <= 1300; i++) {
		val = i*10;
		val2 = (i+1)*10;
		check_store_range(mt, base + wide(val), base + wide(val2),
				  xa_mk_value(val), 0);
		MT_BUG_ON(mt, mt_height(mt) >= 4);
	}
	/*  Cause a 3 child split all the way up the tree. */
	for (i = 5; i < 215; i += 10) {
		check_store_range(mt, base + wide(11450 + i),
				  base + wide(11450 + i + 1), NULL, 0);
		mt_validate(mt);
	}
	for (i = 5; i < 65; i += 10) {
		check_store_range(mt, base + wide(11770 + i),
				  base + wide(11770 + i + 1), NULL, 0);
		mt_validate(mt);
	}

	MT_BUG_ON(mt, mt_height(mt) >= 4);
	for (i = 5; i < 45; i += 10) {
		check_store_range(mt, base + wide(11700 + i),
				  base + wide(11700 + i + 1), NULL, 0);
		mt_validate(mt);
	}
	if (!MAPLE_32BIT)
		MT_BUG_ON(mt, mt_height(mt) < 4);
	mtree_destroy(mt);
}

static noinline void __init check_next_entry(struct maple_tree *mt)
{
	void *entry = NULL;
	unsigned long limit = 30, i = 0;
	MA_STATE(mas, mt, i, i);

	MT_BUG_ON(mt, !mtree_empty(mt));

	check_seq(mt, limit, false);
	rcu_read_lock();

	/* Check the first one and get ma_state in the correct state. */
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(i++));
	for ( ; i <= limit + 1; i++) {
		entry = mas_next(&mas, limit);
		if (i > limit)
			MT_BUG_ON(mt, entry != NULL);
		else
			MT_BUG_ON(mt, xa_mk_value(i) != entry);
	}
	rcu_read_unlock();
	mtree_destroy(mt);
}

static noinline void __init check_prev_entry(struct maple_tree *mt)
{
	unsigned long index = 16;
	void *value;
	int i;

	MA_STATE(mas, mt, index, index);

	MT_BUG_ON(mt, !mtree_empty(mt));
	check_seq(mt, 30, false);

	rcu_read_lock();
	value = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, value != xa_mk_value(index));
	value = mas_prev(&mas, 0);
	MT_BUG_ON(mt, value != xa_mk_value(index - 1));
	rcu_read_unlock();
	mtree_destroy(mt);

	/* Check limits on prev */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	for (i = 0; i <= index; i++) {
		mas_set_range(&mas, i*10, i*10+5);
		mas_store_gfp(&mas, xa_mk_value(i), GFP_KERNEL);
	}

	mas_set(&mas, 20);
	value = mas_walk(&mas);
	MT_BUG_ON(mt, value != xa_mk_value(2));

	value = mas_prev(&mas, 19);
	MT_BUG_ON(mt, value != NULL);

	mas_set(&mas, 80);
	value = mas_walk(&mas);
	MT_BUG_ON(mt, value != xa_mk_value(8));

	value = mas_prev(&mas, 76);
	MT_BUG_ON(mt, value != NULL);

	mas_unlock(&mas);
}

static noinline void __init check_store_null(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, ULONG_MAX);

	/*
	 * Store NULL at range [0, ULONG_MAX] to an empty tree should result
	 * in an empty tree
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	mas_store_gfp(&mas, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));
	mas_unlock(&mas);
	mtree_destroy(mt);

	/*
	 * Store NULL at any range to an empty tree should result in an empty
	 * tree
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	mas_set_range(&mas, 3, 10);
	mas_store_gfp(&mas, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));
	mas_unlock(&mas);
	mtree_destroy(mt);

	/*
	 * Store NULL at range [0, ULONG_MAX] to a single entry tree should
	 * result in an empty tree
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	mas_set(&mas, 0);
	mas_store_gfp(&mas, &mas, GFP_KERNEL);
	mas_set_range(&mas, 0, ULONG_MAX);
	mas_store_gfp(&mas, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));
	mas_unlock(&mas);
	mtree_destroy(mt);

	/*
	 * Store NULL at range [0, n] to a single entry tree should
	 * result in an empty tree
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	mas_set(&mas, 0);
	mas_store_gfp(&mas, &mas, GFP_KERNEL);
	mas_set_range(&mas, 0, 5);
	mas_store_gfp(&mas, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));
	mas_unlock(&mas);
	mtree_destroy(mt);

	/*
	 * Store NULL at range [m, n] where m > 0 to a single entry tree
	 * should still be a single entry tree
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	mas_set(&mas, 0);
	mas_store_gfp(&mas, &mas, GFP_KERNEL);
	mas_set_range(&mas, 2, 5);
	mas_store_gfp(&mas, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, mtree_empty(mt));
//	MT_BUG_ON(mt, xa_is_node(mas_root(&mas)));
	mas_unlock(&mas);
	mtree_destroy(mt);

	/*
	 * Store NULL at range [0, ULONG_MAX] to a tree with node should
	 * result in an empty tree
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	mas_set_range(&mas, 1, 3);
	mas_store_gfp(&mas, &mas, GFP_KERNEL);
//	MT_BUG_ON(mt, !xa_is_node(mas_root(&mas)));
	mas_set_range(&mas, 0, ULONG_MAX);
	mas_store_gfp(&mas, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));
	mas_unlock(&mas);
	mtree_destroy(mt);
}

static noinline void __init check_root_expand(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, 0);
	void *ptr;

	mas_lock(&mas);
	mas_set(&mas, 3);
	ptr = mas_walk(&mas);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, ptr != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);

	ptr = &mas;
	mas_set(&mas, 1);
	mas_store_gfp(&mas, ptr, GFP_KERNEL);

	mas_set(&mas, 0);
	ptr = mas_walk(&mas);
	MT_BUG_ON(mt, ptr != NULL);

	mas_set(&mas, 1);
	ptr = mas_walk(&mas);
	MT_BUG_ON(mt, ptr != &mas);

	mas_set(&mas, 2);
	ptr = mas_walk(&mas);
	MT_BUG_ON(mt, ptr != NULL);
	mas_unlock(&mas);
	mtree_destroy(mt);

	mt_init_flags(mt, 0);
	mas_lock(&mas);

	mas_set(&mas, 0);
	ptr = &mas;
	mas_store_gfp(&mas, ptr, GFP_KERNEL);

	mas_set(&mas, 5);
	ptr = mas_walk(&mas);
	MT_BUG_ON(mt, ptr != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);

	mas_set_range(&mas, 0, 100);
	ptr = mas_walk(&mas);
	MT_BUG_ON(mt, ptr != &mas);
	MT_BUG_ON(mt, mas.last != 0);
	mas_unlock(&mas);
	mtree_destroy(mt);

	mt_init_flags(mt, 0);
	mas_lock(&mas);

	mas_set(&mas, 0);
	ptr = (void *)((unsigned long)&mas | 1UL);
	mas_store_gfp(&mas, ptr, GFP_KERNEL);
	ptr = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, ptr != NULL);
	MT_BUG_ON(mt, (mas.index != 1) || (mas.last != ULONG_MAX));

	mas_set(&mas, 1);
	ptr = mas_prev(&mas, 0);
	MT_BUG_ON(mt, (mas.index != 0) || (mas.last != 0));
	MT_BUG_ON(mt, ptr != (void *)((unsigned long)&mas | 1UL));

	mas_unlock(&mas);

	mtree_destroy(mt);

	mt_init_flags(mt, 0);
	mas_lock(&mas);
	mas_set(&mas, 0);
	ptr = (void *)((unsigned long)&mas | 2UL);
	mas_store_gfp(&mas, ptr, GFP_KERNEL);
	ptr = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, ptr != NULL);
	MT_BUG_ON(mt, (mas.index != 1) || (mas.last != mas_tree_max(&mas)));

	mas_set(&mas, 1);
	ptr = mas_prev(&mas, 0);
	MT_BUG_ON(mt, (mas.index != 0) || (mas.last != 0));
	MT_BUG_ON(mt, ptr != (void *)((unsigned long)&mas | 2UL));

	mas_unlock(&mas);
}

static noinline void __init check_deficient_node(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, 0);
	int count;

	mas_lock(&mas);
	for (count = 0; count < 10; count++) {
		mas_set(&mas, count);
		mas_store_gfp(&mas, xa_mk_value(count), GFP_KERNEL);
	}

	for (count = 20; count < 39; count++) {
		mas_set(&mas, count);
		mas_store_gfp(&mas, xa_mk_value(count), GFP_KERNEL);
	}

	for (count = 10; count < 12; count++) {
		mas_set(&mas, count);
		mas_store_gfp(&mas, xa_mk_value(count), GFP_KERNEL);
	}
	mas_unlock(&mas);
	mt_validate(mt);
}

static noinline void __init check_node_overwrite(struct maple_tree *mt)
{
	int i, max = 4000;

	for (i = 0; i < max; i++)
		mtree_test_store_range(mt, i*100, i*100 + 50, xa_mk_value(i*100));

	mtree_test_store_range(mt, 319951, 367950, NULL);
	/*mt_dump(mt, mt_dump_dec); */
	mt_validate(mt);
}

#if defined(BENCH_SLOT_STORE)
static noinline void __init bench_slot_store(struct maple_tree *mt)
{
	int i, brk = 105, max = 1040, brk_start = 100, count = 20000000;

	for (i = 0; i < max; i += 10)
		mtree_store_range(mt, i, i + 5, xa_mk_value(i), GFP_KERNEL);

	for (i = 0; i < count; i++) {
		mtree_store_range(mt, brk, brk, NULL, GFP_KERNEL);
		mtree_store_range(mt, brk_start, brk, xa_mk_value(brk),
				  GFP_KERNEL);
	}
}
#endif

#if defined(BENCH_NODE_STORE)
static noinline void __init bench_node_store(struct maple_tree *mt)
{
	int i, overwrite = 76, max = 240, count = 20000000;

	for (i = 0; i < max; i += 10)
		mtree_store_range(mt, i, i + 5, xa_mk_value(i), GFP_KERNEL);

	for (i = 0; i < count; i++) {
		mtree_store_range(mt, overwrite,  overwrite + 15,
				  xa_mk_value(overwrite), GFP_KERNEL);

		overwrite += 5;
		if (overwrite >= 135)
			overwrite = 76;
	}
}
#endif

#if defined(BENCH_AWALK)
static noinline void __init bench_awalk(struct maple_tree *mt)
{
	int i, max = 2500, count = 50000000;
	MA_STATE(mas, mt, 1470, 1470);

	for (i = 0; i < max; i += 10)
		mtree_store_range(mt, i, i + 5, xa_mk_value(i), GFP_KERNEL);

	mtree_store_range(mt, 1470, 1475, NULL, GFP_KERNEL);

	for (i = 0; i < count; i++) {
		mas_empty_area_rev(&mas, 0, 2000, 10);
		mas_reset(&mas);
	}
}
#endif

#if defined(BENCH_AWALK_VMA)
/* Simulated process VMA layout for top-down gap benchmarks (4K, 64K, 2M). */
static noinline void __init bench_awalk_vma(struct maple_tree *mt)
{
	const unsigned long page = 4096, groups = 800;
	const unsigned long sizes[] = { page, 16 * page, 512 * page };
	unsigned long mmap_base = (ULONG_MAX / 2 + 1) & ~(page - 1);
	unsigned long top, hole, expected[3] = { 0 };
	int i, count = 20000000;
	MA_STATE(mas, mt, 0, 0);

	mtree_store_range(mt, 64 * page, 320 * page - 1, xa_mk_value(1),
			  GFP_KERNEL);
	mtree_store_range(mt, 320 * page, 324 * page - 1, xa_mk_value(2),
			  GFP_KERNEL);
	mtree_store_range(mt, 324 * page, 1348 * page - 1, xa_mk_value(3),
			  GFP_KERNEL);
	mtree_store_range(mt, ULONG_MAX - 2048 * page + 1, ULONG_MAX - page,
			  xa_mk_value(4), GFP_KERNEL);

	top = mmap_base;
	for (i = 0; i < groups; i++) {
		hole = (i % 64 == 63) ? 16 * page : page;
		if (i == 63)
			expected[1] = top - 1;
		top -= hole;
		mtree_store_range(mt, top - 40 * page, top - 1,
				  xa_mk_value(i), GFP_KERNEL);
		mtree_store_range(mt, top - 48 * page, top - 40 * page - 1,
				  xa_mk_value(i), GFP_KERNEL);
		mtree_store_range(mt, top - 50 * page, top - 48 * page - 1,
				  xa_mk_value(i), GFP_KERNEL);
		mtree_store_range(mt, top - 51 * page, top - 50 * page - 1,
				  xa_mk_value(i), GFP_KERNEL);
		top -= 51 * page;
	}
	expected[0] = mmap_base - 1;
	expected[2] = top - 1;

	for (i = 0; i < count; i++) {
		int s = i % 3;

		mas_reset(&mas);
		if (mas_empty_area_rev(&mas, 0, mmap_base - 1, sizes[s]) ||
		    mas.last != expected[s]) {
			MT_BUG_ON(mt, 1);
			break;
		}
	}
}
#endif

#if defined(BENCH_WALK)
static noinline void __init bench_walk(struct maple_tree *mt)
{
	int i, max = 2500, count = 550000000;
	MA_STATE(mas, mt, 1470, 1470);

	for (i = 0; i < max; i += 10)
		mtree_store_range(mt, i, i + 5, xa_mk_value(i), GFP_KERNEL);

	for (i = 0; i < count; i++) {
		mas_walk(&mas);
		mas_reset(&mas);
	}

}
#endif

#if defined(BENCH_LOAD)
static noinline void __init bench_load(struct maple_tree *mt)
{
	int i, max = 2500, count = 550000000;

	for (i = 0; i < max; i += 10)
		mtree_store_range(mt, i, i + 5, xa_mk_value(i), GFP_KERNEL);

	for (i = 0; i < count; i++)
		mtree_load(mt, 1470);
}
#endif

#if defined(BENCH_MT_FOR_EACH)
static noinline void __init bench_mt_for_each(struct maple_tree *mt)
{
	int i, count = 1000000;
	unsigned long max = 2500, index = 0;
	void *entry;

	for (i = 0; i < max; i += 5)
		mtree_store_range(mt, i, i + 4, xa_mk_value(i), GFP_KERNEL);

	for (i = 0; i < count; i++) {
		unsigned long j = 0;

		mt_for_each(mt, entry, index, max) {
			MT_BUG_ON(mt, entry != xa_mk_value(j));
			j += 5;
		}

		index = 0;
	}

}
#endif

#if defined(BENCH_MAS_FOR_EACH)
static noinline void __init bench_mas_for_each(struct maple_tree *mt)
{
	int i, count = 1000000;
	unsigned long max = 2500;
	void *entry;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i < max; i += 5) {
		int gap = 4;

		if (i % 30 == 0)
			gap = 3;
		mtree_store_range(mt, i, i + gap, xa_mk_value(i), GFP_KERNEL);
	}

	rcu_read_lock();
	for (i = 0; i < count; i++) {
		unsigned long j = 0;

		mas_for_each(&mas, entry, max) {
			MT_BUG_ON(mt, entry != xa_mk_value(j));
			j += 5;
		}
		mas_set(&mas, 0);
	}
	rcu_read_unlock();

}
#endif
#if defined(BENCH_MAS_PREV)
static noinline void __init bench_mas_prev(struct maple_tree *mt)
{
	int i, count = 1000000;
	unsigned long max = 2500;
	void *entry;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i < max; i += 5) {
		int gap = 4;

		if (i % 30 == 0)
			gap = 3;
		mtree_store_range(mt, i, i + gap, xa_mk_value(i), GFP_KERNEL);
	}

	rcu_read_lock();
	for (i = 0; i < count; i++) {
		unsigned long j = 2495;

		mas_set(&mas, ULONG_MAX);
		while ((entry = mas_prev(&mas, 0)) != NULL) {
			MT_BUG_ON(mt, entry != xa_mk_value(j));
			j -= 5;
		}
	}
	rcu_read_unlock();

}
#endif
static noinline void __init check_forking_dontcopy(struct maple_tree *mt,
						   int nr_entries)
{
	struct maple_tree src, newmt;
	struct rw_semaphore src_lock, newmt_lock;
	void *val;
	int i, ret;
	MA_STATE(mas, &src, 0, 0);
	MA_STATE(newmas, &newmt, 0, 0);

	init_rwsem(&src_lock);
	init_rwsem(&newmt_lock);

	/* Clear entries across leaves while replacing survivors in place. */
	mt_init_flags(&newmt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&newmt, &newmt_lock);
	down_write_nested(&newmt_lock, SINGLE_DEPTH_NESTING);

	ret = __mt_dup(mt, &newmt, GFP_KERNEL);
	MT_BUG_ON(&newmt, ret != 0);

	mas_set(&newmas, 0);
	mas_for_each(&newmas, val, ULONG_MAX) {
		i = xa_to_value(val);
		if ((i >= 10 && i <= 45) || (i % 3 == 0)) {
			__mas_set_range(&newmas, i * 10, i * 10 + 5);
			ret = mas_store_gfp(&newmas, NULL, GFP_KERNEL);
			MT_BUG_ON(&newmt, ret != 0);
			mas_pause(&newmas);
			continue;
		}
		mas_replace_entry(&newmas, xa_mk_value(i + 1000));
	}
	mas_destroy(&newmas);
	mt_validate(&newmt);

	for (i = 0; i <= nr_entries; i++) {
		val = mtree_load(&newmt, i * 10);
		if ((i >= 10 && i <= 45) || (i % 3 == 0))
			MT_BUG_ON(&newmt, val != NULL);
		else
			MT_BUG_ON(&newmt, val != xa_mk_value(i + 1000));
	}
	__mt_destroy(&newmt);
	up_write(&newmt_lock);

	/* Collapse duplicated tree down to a root leaf mid-fork. */
	mt_init_flags(&newmt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&newmt, &newmt_lock);
	down_write_nested(&newmt_lock, SINGLE_DEPTH_NESTING);

	ret = __mt_dup(mt, &newmt, GFP_KERNEL);
	MT_BUG_ON(&newmt, ret != 0);

	mas_set(&newmas, 0);
	mas_for_each(&newmas, val, ULONG_MAX) {
		i = xa_to_value(val);
		if (i < nr_entries - 2) {
			__mas_set_range(&newmas, i * 10, i * 10 + 5);
			ret = mas_store_gfp(&newmas, NULL, GFP_KERNEL);
			MT_BUG_ON(&newmt, ret != 0);
			mas_pause(&newmas);
			continue;
		}
		mas_replace_entry(&newmas, xa_mk_value(i + 2000));
	}
	mas_destroy(&newmas);
	mt_validate(&newmt);

	for (i = 0; i <= nr_entries; i++) {
		val = mtree_load(&newmt, i * 10);
		if (i < nr_entries - 2)
			MT_BUG_ON(&newmt, val != NULL);
		else
			MT_BUG_ON(&newmt, val != xa_mk_value(i + 2000));
	}
	__mt_destroy(&newmt);
	up_write(&newmt_lock);

	/* Collapse duplicated range leaf into a dense leaf mid-fork. */
	mt_init_flags(&src, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&src, &src_lock);
	mt_init_flags(&newmt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&newmt, &newmt_lock);

	down_write(&src_lock);
	mas_set_range(&mas, 0, 0);
	mas_store_gfp(&mas, xa_mk_value(0), GFP_KERNEL);
	mas_set_range(&mas, 1, 2);
	mas_store_gfp(&mas, xa_mk_value(1), GFP_KERNEL);
	for (i = 3; i <= 30; i++) {
		mas_set_range(&mas, i, i);
		mas_store_gfp(&mas, xa_mk_value(i), GFP_KERNEL);
	}
	mas_set_range(&mas, 31, 35);
	mas_store_gfp(&mas, xa_mk_value(31), GFP_KERNEL);
	for (i = 40; i <= 200; i += 10) {
		mas_set_range(&mas, i, i + 5);
		mas_store_gfp(&mas, xa_mk_value(i), GFP_KERNEL);
	}
	mas_destroy(&mas);

	down_write_nested(&newmt_lock, SINGLE_DEPTH_NESTING);
	ret = __mt_dup(&src, &newmt, GFP_KERNEL);
	MT_BUG_ON(&newmt, ret != 0);

	mas_set(&newmas, 0);
	mas_for_each(&newmas, val, ULONG_MAX) {
		i = xa_to_value(val);
		if (i >= 1 && i <= 8) {
			ret = mas_store_gfp(&newmas, NULL, GFP_KERNEL);
			MT_BUG_ON(&newmt, ret != 0);
			mas_pause(&newmas);
			continue;
		}
		mas_replace_entry(&newmas, xa_mk_value(i + 500));
	}
	mas_destroy(&newmas);
	mt_validate(&newmt);

	MT_BUG_ON(&newmt, mtree_load(&newmt, 0) != xa_mk_value(500));
	for (i = 1; i <= 8; i++)
		MT_BUG_ON(&newmt, mtree_load(&newmt, i) != NULL);
	for (i = 9; i <= 30; i++)
		MT_BUG_ON(&newmt, mtree_load(&newmt, i) != xa_mk_value(i + 500));
	MT_BUG_ON(&newmt, mtree_load(&newmt, 31) != xa_mk_value(531));
	__mt_destroy(&newmt);
	__mt_destroy(&src);
	up_write(&newmt_lock);
	up_write(&src_lock);

	/* Single-entry [0, 0] root pointer replacement. */
	mt_init_flags(&src, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&src, &src_lock);
	mt_init_flags(&newmt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&newmt, &newmt_lock);

	down_write(&src_lock);
	mas_set_range(&mas, 0, 0);
	mas_store_gfp(&mas, xa_mk_value(7), GFP_KERNEL);
	mas_destroy(&mas);

	down_write_nested(&newmt_lock, SINGLE_DEPTH_NESTING);
	ret = __mt_dup(&src, &newmt, GFP_KERNEL);
	MT_BUG_ON(&newmt, ret != 0);

	mas_set(&newmas, 0);
	mas_for_each(&newmas, val, ULONG_MAX) {
		MT_BUG_ON(&newmt, val != xa_mk_value(7));
		mas_replace_entry(&newmas, xa_mk_value(42));
	}
	mas_destroy(&newmas);
	mt_validate(&newmt);
	MT_BUG_ON(&newmt, mtree_load(&newmt, 0) != xa_mk_value(42));
	__mt_destroy(&newmt);
	__mt_destroy(&src);
	up_write(&newmt_lock);
	up_write(&src_lock);
}

#if defined(BENCH_MAS_FIND_MARKED)
static noinline void __init bench_mas_find_marked(struct maple_tree *mt)
{
	const int count = 400000;
	const unsigned long max = 16383;
	unsigned long checksum = 0;
	int i;
	void *entry;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i <= (int)max; i += 8) {
		mtree_store_range(mt, i, i + 5, xa_mk_value(i), GFP_KERNEL);
		mtree_set_mark(mt, i, 3);
		if (i & 32)
			mtree_set_mark(mt, i, 5);
	}

	rcu_read_lock();
	for (i = 0; i < count; i++) {
		mas_set(&mas, 0);
		while ((entry = mas_find_marked(&mas, max, 3)) != NULL)
			checksum += xa_to_value(entry);
	}
	rcu_read_unlock();

	pr_info("bench_mas_find_marked checksum=%lu\n", checksum);
}
#endif

#if defined(BENCH_CYCLIC) || defined(BENCH_CYCLIC_ALLOC)
/*
 * A directory's offset map: entries allocated by the cursor and the oldest
 * removed as new ones come, so the map holds @n while @count churn through.
 */
static noinline void __init bench_cyclic(struct maple_tree *mt)
{
	unsigned long n = 1000000, count = 2000000, i, index, next = 2;
	int ret;

	for (i = 0; i < n; i++) {
		ret = mtree_alloc_cyclic(mt, &index, xa_mk_value(i), 2, ULONG_MAX,
					 &next, GFP_KERNEL);
		MT_BUG_ON(mt, ret);
	}

	for (i = 0; i < count; i++) {
		mtree_erase(mt, 2 + i);
		ret = mtree_alloc_cyclic(mt, &index, xa_mk_value(i), 2, ULONG_MAX,
					 &next, GFP_KERNEL);
		MT_BUG_ON(mt, ret);
	}
}
#endif

/* check_forking - simulate the kernel forking sequence with the tree. */
static noinline void __init check_forking(void)
{
	struct maple_tree mt, newmt;
	int i, nr_entries = 134, ret;
	void *val;
	MA_STATE(mas, &mt, 0, 0);
	MA_STATE(newmas, &newmt, 0, 0);
	struct rw_semaphore mt_lock, newmt_lock;

	init_rwsem(&mt_lock);
	init_rwsem(&newmt_lock);

	mt_init_flags(&mt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&mt, &mt_lock);

	mt_init_flags(&newmt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&newmt, &newmt_lock);

	down_write(&mt_lock);
	for (i = 0; i <= nr_entries; i++) {
		mas_set_range(&mas, i*10, i*10 + 5);
		mas_store_gfp(&mas, xa_mk_value(i), GFP_KERNEL);
	}

	down_write_nested(&newmt_lock, SINGLE_DEPTH_NESTING);
	ret = __mt_dup(&mt, &newmt, GFP_KERNEL);
	if (ret) {
		pr_err("OOM!");
		BUG_ON(1);
	}

	mas_set(&newmas, 0);
	mas_for_each(&newmas, val, ULONG_MAX)
		mas_replace_entry(&newmas, val);

	mas_destroy(&newmas);
	mas_destroy(&mas);
	mt_validate(&newmt);
	__mt_destroy(&newmt);
	up_write(&newmt_lock);

	check_forking_dontcopy(&mt, nr_entries);

	__mt_destroy(&mt);
	up_write(&mt_lock);
}

static noinline void __init check_iteration(struct maple_tree *mt)
{
	int i, nr_entries = 125;
	void *val;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i <= nr_entries; i++)
		mtree_store_range(mt, i * 10, i * 10 + 9,
				  xa_mk_value(i), GFP_KERNEL);

	mt_set_non_kernel(99999);

	i = 0;
	mas_lock(&mas);
	mas_for_each(&mas, val, 925) {
		MT_BUG_ON(mt, mas.index != i * 10);
		MT_BUG_ON(mt, mas.last != i * 10 + 9);
		/* Overwrite end of entry 92 */
		if (i == 92) {
			mas.index = 925;
			mas.last = 929;
			mas_store(&mas, val);
		}
		i++;
	}
	/* Ensure mas_find() gets the next value */
	val = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, val != xa_mk_value(i));

	mas_set(&mas, 0);
	i = 0;
	mas_for_each(&mas, val, 785) {
		MT_BUG_ON(mt, mas.index != i * 10);
		MT_BUG_ON(mt, mas.last != i * 10 + 9);
		/* Overwrite start of entry 78 */
		if (i == 78) {
			mas.index = 780;
			mas.last = 785;
			mas_store(&mas, val);
		} else {
			i++;
		}
	}
	val = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, val != xa_mk_value(i));

	mas_set(&mas, 0);
	i = 0;
	mas_for_each(&mas, val, 765) {
		MT_BUG_ON(mt, mas.index != i * 10);
		MT_BUG_ON(mt, mas.last != i * 10 + 9);
		/* Overwrite end of entry 76 and advance to the end */
		if (i == 76) {
			mas.index = 760;
			mas.last = 765;
			mas_store(&mas, val);
		}
		i++;
	}
	/* Make sure the next find returns the one after 765, 766-769 */
	val = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, val != xa_mk_value(76));
	mas_unlock(&mas);
	mas_destroy(&mas);
	mt_set_non_kernel(0);
}

static noinline void __init check_mas_store_gfp(struct maple_tree *mt)
{

	struct maple_tree newmt;
	int i, nr_entries = 135;
	void *val;
	MA_STATE(mas, mt, 0, 0);
	MA_STATE(newmas, mt, 0, 0);

	for (i = 0; i <= nr_entries; i++)
		mtree_store_range(mt, i*10, i*10 + 5,
				  xa_mk_value(i), GFP_KERNEL);

	mt_set_non_kernel(99999);
	mt_init_flags(&newmt, MT_FLAGS_ALLOC_RANGE);
	newmas.tree = &newmt;
	rcu_read_lock();
	mas_lock(&newmas);
	mas_reset(&newmas);
	mas_set(&mas, 0);
	mas_for_each(&mas, val, ULONG_MAX) {
		newmas.index = mas.index;
		newmas.last = mas.last;
		mas_store_gfp(&newmas, val, GFP_KERNEL);
	}
	mas_unlock(&newmas);
	rcu_read_unlock();
	mt_validate(&newmt);
	mt_set_non_kernel(0);
	mtree_destroy(&newmt);
}

#if defined(BENCH_FORK)
static noinline void __init bench_forking(void)
{
	struct maple_tree mt, newmt;
	int i, nr_entries = 134, nr_fork = 80000, ret;
	void *val;
	MA_STATE(mas, &mt, 0, 0);
	MA_STATE(newmas, &newmt, 0, 0);
	struct rw_semaphore mt_lock, newmt_lock;

	init_rwsem(&mt_lock);
	init_rwsem(&newmt_lock);

	mt_init_flags(&mt, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
	mt_set_external_lock(&mt, &mt_lock);

	down_write(&mt_lock);
	for (i = 0; i <= nr_entries; i++) {
		mas_set_range(&mas, i*10, i*10 + 5);
		mas_store_gfp(&mas, xa_mk_value(i), GFP_KERNEL);
	}

	for (i = 0; i < nr_fork; i++) {
		mt_init_flags(&newmt,
			      MT_FLAGS_ALLOC_RANGE | MT_FLAGS_LOCK_EXTERN);
		mt_set_external_lock(&newmt, &newmt_lock);

		down_write_nested(&newmt_lock, SINGLE_DEPTH_NESTING);
		ret = __mt_dup(&mt, &newmt, GFP_KERNEL);
		if (ret) {
			pr_err("OOM!");
			BUG_ON(1);
		}

		mas_set(&newmas, 0);
		mas_for_each(&newmas, val, ULONG_MAX)
			mas_store(&newmas, val);

		mas_destroy(&newmas);
		mt_validate(&newmt);
		__mt_destroy(&newmt);
		up_write(&newmt_lock);
	}
	mas_destroy(&mas);
	__mt_destroy(&mt);
	up_write(&mt_lock);
}
#endif

static noinline void __init next_prev_test(struct maple_tree *mt)
{
	int i, nr_entries;
	void *val;
	MA_STATE(mas, mt, 0, 0);
	unsigned long last_index;

	if (MAPLE_32BIT) {
		nr_entries = 500;
		last_index = 0x138e;
	} else {
		nr_entries = 200;
		last_index = 0x7d6;
	}

	for (i = 0; i <= nr_entries; i++)
		mtree_store_range(mt, i*10, i*10 + 5,
				  xa_mk_value(i), GFP_KERNEL);

	mas_lock(&mas);
	for (i = 0; i <= nr_entries / 2; i++) {
		mas_next(&mas, 1000);
		if (mas_is_none(&mas))
			break;

	}
	mas_reset(&mas);
	mas_set(&mas, 0);
	i = 0;
	mas_for_each(&mas, val, 1000) {
		i++;
	}

	mas_reset(&mas);
	mas_set(&mas, 0);
	i = 0;
	mas_for_each(&mas, val, 1000) {
		mas_pause(&mas);
		i++;
	}

	/*
	 * 680 - 685 = 0x61a00001930c
	 * 686 - 689 = NULL;
	 * 690 - 695 = 0x61a00001930c
	 * Check simple next/prev
	 */
	mas_set(&mas, 686);
	val = mas_walk(&mas);
	MT_BUG_ON(mt, val != NULL);

	val = mas_next(&mas, 1000);
	MT_BUG_ON(mt, val != xa_mk_value(690 / 10));
	MT_BUG_ON(mt, mas.index != 690);
	MT_BUG_ON(mt, mas.last != 695);

	val = mas_prev(&mas, 0);
	MT_BUG_ON(mt, val != xa_mk_value(680 / 10));
	MT_BUG_ON(mt, mas.index != 680);
	MT_BUG_ON(mt, mas.last != 685);

	val = mas_next(&mas, 1000);
	MT_BUG_ON(mt, val != xa_mk_value(690 / 10));
	MT_BUG_ON(mt, mas.index != 690);
	MT_BUG_ON(mt, mas.last != 695);

	val = mas_next(&mas, 1000);
	MT_BUG_ON(mt, val != xa_mk_value(700 / 10));
	MT_BUG_ON(mt, mas.index != 700);
	MT_BUG_ON(mt, mas.last != 705);

	/* Check across node boundaries of the tree */
	mas_set(&mas, 70);
	val = mas_walk(&mas);
	MT_BUG_ON(mt, val != xa_mk_value(70 / 10));
	MT_BUG_ON(mt, mas.index != 70);
	MT_BUG_ON(mt, mas.last != 75);

	val = mas_next(&mas, 1000);
	MT_BUG_ON(mt, val != xa_mk_value(80 / 10));
	MT_BUG_ON(mt, mas.index != 80);
	MT_BUG_ON(mt, mas.last != 85);

	val = mas_prev(&mas, 70);
	MT_BUG_ON(mt, val != xa_mk_value(70 / 10));
	MT_BUG_ON(mt, mas.index != 70);
	MT_BUG_ON(mt, mas.last != 75);

	/* Check running off the end and back on */
	mas_set(&mas, nr_entries * 10);
	val = mas_walk(&mas);
	MT_BUG_ON(mt, val != xa_mk_value(nr_entries));
	MT_BUG_ON(mt, mas.index != (nr_entries * 10));
	MT_BUG_ON(mt, mas.last != (nr_entries * 10 + 5));

	val = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, val != NULL);
	MT_BUG_ON(mt, mas.index != last_index);
	MT_BUG_ON(mt, mas.last != mas_tree_max(&mas));

	val = mas_prev(&mas, 0);
	MT_BUG_ON(mt, val != xa_mk_value(nr_entries));
	MT_BUG_ON(mt, mas.index != (nr_entries * 10));
	MT_BUG_ON(mt, mas.last != (nr_entries * 10 + 5));

	/* Check running off the start and back on */
	mas_reset(&mas);
	mas_set(&mas, 10);
	val = mas_walk(&mas);
	MT_BUG_ON(mt, val != xa_mk_value(1));
	MT_BUG_ON(mt, mas.index != 10);
	MT_BUG_ON(mt, mas.last != 15);

	val = mas_prev(&mas, 0);
	MT_BUG_ON(mt, val != xa_mk_value(0));
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 5);

	val = mas_prev(&mas, 0);
	MT_BUG_ON(mt, val != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 5);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	mas.index = 0;
	mas.last = 5;
	mas_store(&mas, NULL);
	mas_reset(&mas);
	mas_set(&mas, 10);
	mas_walk(&mas);

	val = mas_prev(&mas, 0);
	MT_BUG_ON(mt, val != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 9);
	mas_unlock(&mas);

	mtree_destroy(mt);

	mt_init(mt);
	mtree_store_range(mt, 0, 0, xa_mk_value(0), GFP_KERNEL);
	mtree_store_range(mt, 5, 5, xa_mk_value(5), GFP_KERNEL);
	rcu_read_lock();
	mas_set(&mas, 5);
	val = mas_prev(&mas, 4);
	MT_BUG_ON(mt, val != NULL);
	rcu_read_unlock();
}

/* Test spanning writes that require balancing right sibling or right cousin */
static noinline void __init check_spanning_relatives(struct maple_tree *mt)
{

	unsigned long i, nr_entries = 1000;

	for (i = 0; i <= nr_entries; i++)
		mtree_store_range(mt, i*10, i*10 + 5,
				  xa_mk_value(i), GFP_KERNEL);

	mtree_store_range(mt, 9365, 9955, NULL, GFP_KERNEL);
}

static noinline void __init check_null_store_find_boundary(struct maple_tree *mt,
					    unsigned long *left_end,
					    unsigned long *right_start,
					    unsigned long *right_end)
{
	MA_STATE(mas, mt, 0, 0);
	struct maple_enode *left_node;
	void *entry;

	mas_lock(&mas);
	mas_set(&mas, 0);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, !entry);
	left_node = mas.node;
	*left_end = mas.max;
	MT_BUG_ON(mt, *left_end == mas_tree_max(&mas));
	*right_start = *left_end + 1;

	mas_set(&mas, *right_start);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, !entry);
	MT_BUG_ON(mt, mas.index != *right_start);
	MT_BUG_ON(mt, mas.node == left_node);
	*right_end = mas.max;
	mas_unlock(&mas);
}

static noinline void __init check_null_store_extend_boundaries(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, 0);
	unsigned long left_end, right_start, right_end;
	void *entry;

	/* NULL extension across both leaf boundaries, across > 1 slot */
	check_seq(mt, 1024, false);
	check_null_store_find_boundary(mt, &left_end, &right_start, &right_end);
	MT_BUG_ON(mt, left_end < 2);

	/* End-1 + end overwrite with NULL in the next node. */
	check_store_range(mt, right_start, right_start, NULL, 0);
	check_store_range(mt, left_end - 1, left_end, NULL, 0);

	mas_lock(&mas);
	mas_set(&mas, left_end - 1);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != left_end - 1);
	MT_BUG_ON(mt, mas.last != right_start);
	mas_unlock(&mas);

	check_load(mt, left_end - 2, xa_mk_value(left_end - 2));
	check_load(mt, right_start + 1, xa_mk_value(right_start + 1));
	mt_validate(mt);

	mtree_destroy(mt);
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);

	check_seq(mt, 1024, false);
	check_null_store_find_boundary(mt, &left_end, &right_start, &right_end);
	MT_BUG_ON(mt, left_end < 1);
	MT_BUG_ON(mt, right_end < right_start + 1);

	/* Start + start+1 overwrite with NULL in the previous node. */
	check_store_range(mt, left_end, left_end, NULL, 0);
	check_store_range(mt, right_start, right_start + 1, NULL, 0);

	mas_lock(&mas);
	mas_set(&mas, left_end);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != left_end);
	MT_BUG_ON(mt, mas.last != right_start + 1);
	mas_unlock(&mas);

	check_load(mt, left_end - 1, xa_mk_value(left_end - 1));
	check_load(mt, right_start + 2, xa_mk_value(right_start + 2));
	mt_validate(mt);
}

#define SPAN_STRESS_LAST	8191
#define SPAN_STRESS_ITERS	60000

static inline u32 span_next_rand(u32 *state)
{
	*state = (*state * 1664525) + 1013904223;
	return *state;
}

static inline void spanning_expected_check(struct maple_tree *mt, u32 *expected,
					   unsigned long index)
{
	void *entry = mtree_load(mt, index);

	if (!expected[index]) {
		MT_BUG_ON(mt, entry != NULL);
		return;
	}

	MT_BUG_ON(mt, !entry);
	MT_BUG_ON(mt, xa_to_value(entry) != (unsigned long)(expected[index] - 1));
}

static noinline void __init check_spanning_write_stress(struct maple_tree *mt)
{
	static u32 expected[SPAN_STRESS_LAST + 1];
	u32 state = 0x243f6a88;
	unsigned long i;

	memset(expected, 0, sizeof(expected));

	for (i = 0; i < 1024; i++) {
		u32 r = span_next_rand(&state);
		unsigned long start = (r >> 8) & SPAN_STRESS_LAST;
		unsigned long last = min(start + (r & 127),
					 (unsigned long)SPAN_STRESS_LAST);
		u32 val = ((r >> 9) & 32767) + 1;
		unsigned long j;

		mtree_store_range(mt, start, last, xa_mk_value(val), GFP_KERNEL);
		for (j = start; j <= last; j++)
			expected[j] = val + 1;
	}

	for (i = 0; i < SPAN_STRESS_ITERS; i++) {
		u32 r = span_next_rand(&state);
		unsigned long start = (r >> 7) & SPAN_STRESS_LAST;
		unsigned long len;
		unsigned long last;
		u32 val = ((r >> 11) & 32767) + 1;
		unsigned long j;

		if ((i & 127) == 0) {
			start = (r & 1) ? 0 : max_t(unsigned long,
					SPAN_STRESS_LAST - ((r >> 9) & 1023), 0);
			len = 2048 + (r & 1023);
		} else if (r & BIT(31)) {
			len = 512 + (r & 2047);
		} else {
			len = r & 255;
		}

		last = min(start + len, (unsigned long)SPAN_STRESS_LAST);

		switch (r % 7) {
		case 0:
		case 1:
		case 2:
			mtree_store_range(mt, start, last, xa_mk_value(val), GFP_KERNEL);
			for (j = start; j <= last; j++)
				expected[j] = val + 1;
			break;
		case 3:
			mtree_store_range(mt, start, last, NULL, GFP_KERNEL);
			for (j = start; j <= last; j++)
				expected[j] = 0;
			break;
		case 4:
			start = (r & 1) ? 0 : SPAN_STRESS_LAST;
			mtree_store(mt, start, xa_mk_value(val), GFP_KERNEL);
			expected[start] = val + 1;
			break;
		case 5:
			mtree_store(mt, start, NULL, GFP_KERNEL);
			expected[start] = 0;
			break;
		default:
			mtree_store_range(mt, start, last,
					(r & BIT(16)) ? NULL : xa_mk_value(val), GFP_KERNEL);
			for (j = start; j <= last; j++)
				expected[j] = (r & BIT(16)) ? 0 : (val + 1);
			break;
		}

		if ((i % 257) == 0) {
			int k;

			for (k = 0; k < 256; k++)
				spanning_expected_check(mt, expected,
						      span_next_rand(&state) & SPAN_STRESS_LAST);
		}

		if ((i % 2048) == 0)
			mt_validate(mt);
	}

	for (i = 0; i <= SPAN_STRESS_LAST; i++)
		spanning_expected_check(mt, expected, i);

	mt_validate(mt);
}

static noinline void __init check_fuzzer(struct maple_tree *mt)
{
	/*
	 * 1. Causes a spanning rebalance of a single root node.
	 * Fixed by setting the correct limit in mast_cp_to_nodes() when the
	 * entire right side is consumed.
	 */
	mtree_test_insert(mt, 88, (void *)0xb1);
	mtree_test_insert(mt, 84, (void *)0xa9);
	mtree_test_insert(mt, 2,  (void *)0x5);
	mtree_test_insert(mt, 4,  (void *)0x9);
	mtree_test_insert(mt, 14, (void *)0x1d);
	mtree_test_insert(mt, 7,  (void *)0xf);
	mtree_test_insert(mt, 12, (void *)0x19);
	mtree_test_insert(mt, 18, (void *)0x25);
	mtree_test_store_range(mt, 8, 18, (void *)0x11);
	mtree_destroy(mt);

	/*
	 * 2. Cause a spanning rebalance of two nodes in root.
	 * Fixed by setting mast->r->max correctly.
	 */
	mt_init_flags(mt, 0);
	mtree_test_store(mt, 87, (void *)0xaf);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_load(mt, 4);
	mtree_test_insert(mt, 4, (void *)0x9);
	mtree_test_store(mt, 8, (void *)0x11);
	mtree_test_store(mt, 44, (void *)0x59);
	mtree_test_store(mt, 68, (void *)0x89);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 43, (void *)0x57);
	mtree_test_insert(mt, 24, (void *)0x31);
	mtree_test_insert(mt, 844, (void *)0x699);
	mtree_test_store(mt, 84, (void *)0xa9);
	mtree_test_store(mt, 4, (void *)0x9);
	mtree_test_erase(mt, 4);
	mtree_test_load(mt, 5);
	mtree_test_erase(mt, 0);
	mtree_destroy(mt);

	/*
	 * 3. Cause a node overflow on copy
	 * Fixed by using the correct check for node size in mas_wr_modify()
	 * Also discovered issue with metadata setting.
	 */
	mt_init_flags(mt, 0);
	mtree_test_store_range(mt, 0, ULONG_MAX, (void *)0x1);
	mtree_test_store(mt, 4, (void *)0x9);
	mtree_test_erase(mt, 5);
	mtree_test_erase(mt, 0);
	mtree_test_erase(mt, 4);
	mtree_test_store(mt, 5, (void *)0xb);
	mtree_test_erase(mt, 5);
	mtree_test_store(mt, 5, (void *)0xb);
	mtree_test_erase(mt, 5);
	mtree_test_erase(mt, 4);
	mtree_test_store(mt, 4, (void *)0x9);
	mtree_test_store(mt, 444, (void *)0x379);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_load(mt, 0);
	mtree_test_store(mt, 5, (void *)0xb);
	mtree_test_erase(mt, 0);
	mtree_destroy(mt);

	/*
	 * 4. spanning store failure due to writing incorrect pivot value at
	 * last slot.
	 * Fixed by setting mast->r->max correctly in mast_cp_to_nodes()
	 *
	 */
	mt_init_flags(mt, 0);
	mtree_test_insert(mt, 261, (void *)0x20b);
	mtree_test_store(mt, 516, (void *)0x409);
	mtree_test_store(mt, 6, (void *)0xd);
	mtree_test_insert(mt, 5, (void *)0xb);
	mtree_test_insert(mt, 1256, (void *)0x9d1);
	mtree_test_store(mt, 4, (void *)0x9);
	mtree_test_erase(mt, 1);
	mtree_test_store(mt, 56, (void *)0x71);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_store(mt, 24, (void *)0x31);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 2263, (void *)0x11af);
	mtree_test_insert(mt, 446, (void *)0x37d);
	mtree_test_store_range(mt, 6, 45, (void *)0xd);
	mtree_test_store_range(mt, 3, 446, (void *)0x7);
	mtree_destroy(mt);

	/*
	 * 5. mas_wr_extend_null() may overflow slots.
	 * Fix by checking against wr_mas->node_end.
	 */
	mt_init_flags(mt, 0);
	mtree_test_store(mt, 48, (void *)0x61);
	mtree_test_store(mt, 3, (void *)0x7);
	mtree_test_load(mt, 0);
	mtree_test_store(mt, 88, (void *)0xb1);
	mtree_test_store(mt, 81, (void *)0xa3);
	mtree_test_insert(mt, 0, (void *)0x1);
	mtree_test_insert(mt, 8, (void *)0x11);
	mtree_test_insert(mt, 4, (void *)0x9);
	mtree_test_insert(mt, 2480, (void *)0x1361);
	mtree_test_insert(mt, ULONG_MAX,
			  (void *)0xffffffffffffffff);
	mtree_test_erase(mt, ULONG_MAX);
	mtree_destroy(mt);

	/*
	 * 6.  When reusing a node with an implied pivot and the node is
	 * shrinking, old data would be left in the implied slot
	 * Fixed by checking the last pivot for the mas->max and clear
	 * accordingly.
	 */
	mt_init_flags(mt, 0);
	mtree_test_erase(mt, 3);
	mtree_test_insert(mt, 22, (void *)0x2d);
	mtree_test_insert(mt, 15, (void *)0x1f);
	mtree_test_load(mt, 2);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 5, (void *)0xb);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 4, (void *)0x9);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 3);
	mtree_test_insert(mt, 22, (void *)0x2d);
	mtree_test_insert(mt, 15, (void *)0x1f);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 8, (void *)0x11);
	mtree_test_load(mt, 2);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 5, (void *)0xb);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 4, (void *)0x9);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 3);
	mtree_test_insert(mt, 22, (void *)0x2d);
	mtree_test_insert(mt, 15, (void *)0x1f);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 8, (void *)0x11);
	mtree_test_insert(mt, 12, (void *)0x19);
	mtree_test_erase(mt, 1);
	mtree_test_store_range(mt, 4, 62, (void *)0x9);
	mtree_test_erase(mt, 62);
	mtree_test_store_range(mt, 1, 0, (void *)0x3);
	mtree_test_insert(mt, 11, (void *)0x17);
	mtree_test_insert(mt, 3, (void *)0x7);
	mtree_test_insert(mt, 3, (void *)0x7);
	mtree_test_store(mt, 62, (void *)0x7d);
	mtree_test_erase(mt, 62);
	mtree_test_store_range(mt, 1, 15, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 22, (void *)0x2d);
	mtree_test_insert(mt, 12, (void *)0x19);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 3, (void *)0x7);
	mtree_test_store(mt, 62, (void *)0x7d);
	mtree_test_erase(mt, 62);
	mtree_test_insert(mt, 122, (void *)0xf5);
	mtree_test_store(mt, 3, (void *)0x7);
	mtree_test_insert(mt, 0, (void *)0x1);
	mtree_test_store_range(mt, 0, 1, (void *)0x1);
	mtree_test_insert(mt, 85, (void *)0xab);
	mtree_test_insert(mt, 72, (void *)0x91);
	mtree_test_insert(mt, 81, (void *)0xa3);
	mtree_test_insert(mt, 726, (void *)0x5ad);
	mtree_test_insert(mt, 0, (void *)0x1);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_store(mt, 51, (void *)0x67);
	mtree_test_insert(mt, 611, (void *)0x4c7);
	mtree_test_insert(mt, 485, (void *)0x3cb);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 0, (void *)0x1);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert_range(mt, 26, 1, (void *)0x35);
	mtree_test_load(mt, 1);
	mtree_test_store_range(mt, 1, 22, (void *)0x3);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_load(mt, 53);
	mtree_test_load(mt, 1);
	mtree_test_store_range(mt, 1, 1, (void *)0x3);
	mtree_test_insert(mt, 222, (void *)0x1bd);
	mtree_test_insert(mt, 485, (void *)0x3cb);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_load(mt, 0);
	mtree_test_insert(mt, 21, (void *)0x2b);
	mtree_test_insert(mt, 3, (void *)0x7);
	mtree_test_store(mt, 621, (void *)0x4db);
	mtree_test_insert(mt, 0, (void *)0x1);
	mtree_test_erase(mt, 5);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_store(mt, 62, (void *)0x7d);
	mtree_test_erase(mt, 62);
	mtree_test_store_range(mt, 1, 0, (void *)0x3);
	mtree_test_insert(mt, 22, (void *)0x2d);
	mtree_test_insert(mt, 12, (void *)0x19);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_store_range(mt, 4, 62, (void *)0x9);
	mtree_test_erase(mt, 62);
	mtree_test_erase(mt, 1);
	mtree_test_load(mt, 1);
	mtree_test_store_range(mt, 1, 22, (void *)0x3);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_load(mt, 53);
	mtree_test_load(mt, 1);
	mtree_test_store_range(mt, 1, 1, (void *)0x3);
	mtree_test_insert(mt, 222, (void *)0x1bd);
	mtree_test_insert(mt, 485, (void *)0x3cb);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_load(mt, 0);
	mtree_test_load(mt, 0);
	mtree_destroy(mt);

	/*
	 * 7. Previous fix was incomplete, fix mas_resuse_node() clearing of old
	 * data by overwriting it first - that way metadata is of no concern.
	 */
	mt_init_flags(mt, 0);
	mtree_test_load(mt, 1);
	mtree_test_insert(mt, 102, (void *)0xcd);
	mtree_test_erase(mt, 2);
	mtree_test_erase(mt, 0);
	mtree_test_load(mt, 0);
	mtree_test_insert(mt, 4, (void *)0x9);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 110, (void *)0xdd);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_insert_range(mt, 5, 0, (void *)0xb);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_store(mt, 112, (void *)0xe1);
	mtree_test_insert(mt, 21, (void *)0x2b);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_insert_range(mt, 110, 2, (void *)0xdd);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_load(mt, 22);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 210, (void *)0x1a5);
	mtree_test_store_range(mt, 0, 2, (void *)0x1);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_erase(mt, 2);
	mtree_test_erase(mt, 22);
	mtree_test_erase(mt, 1);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_load(mt, 112);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_insert_range(mt, 1, 2, (void *)0x3);
	mtree_test_erase(mt, 0);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_erase(mt, 0);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_erase(mt, 2);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert_range(mt, 1, 2, (void *)0x3);
	mtree_test_erase(mt, 0);
	mtree_test_erase(mt, 2);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_load(mt, 112);
	mtree_test_store_range(mt, 110, 12, (void *)0xdd);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_load(mt, 110);
	mtree_test_insert_range(mt, 4, 71, (void *)0x9);
	mtree_test_load(mt, 2);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_insert_range(mt, 11, 22, (void *)0x17);
	mtree_test_erase(mt, 12);
	mtree_test_store(mt, 2, (void *)0x5);
	mtree_test_load(mt, 22);
	mtree_destroy(mt);

	/*
	 * 8.  When rebalancing or spanning_rebalance(), the max of the new node
	 * may be set incorrectly to the final pivot and not the right max.
	 * Fix by setting the left max to orig right max if the entire node is
	 * consumed.
	 */
	mt_init_flags(mt, 0);
	mtree_test_store(mt, 6, (void *)0xd);
	mtree_test_store(mt, 67, (void *)0x87);
	mtree_test_insert(mt, 15, (void *)0x1f);
	mtree_test_insert(mt, 6716, (void *)0x3479);
	mtree_test_store(mt, 61, (void *)0x7b);
	mtree_test_insert(mt, 13, (void *)0x1b);
	mtree_test_store(mt, 8, (void *)0x11);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_load(mt, 0);
	mtree_test_erase(mt, 67167);
	mtree_test_insert_range(mt, 6, 7167, (void *)0xd);
	mtree_test_insert(mt, 6, (void *)0xd);
	mtree_test_erase(mt, 67);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 667167);
	mtree_test_insert(mt, 6, (void *)0xd);
	mtree_test_store(mt, 67, (void *)0x87);
	mtree_test_insert(mt, 5, (void *)0xb);
	mtree_test_erase(mt, 1);
	mtree_test_insert(mt, 6, (void *)0xd);
	mtree_test_erase(mt, 67);
	mtree_test_insert(mt, 15, (void *)0x1f);
	mtree_test_insert(mt, 67167, (void *)0x20cbf);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_load(mt, 7);
	mtree_test_insert(mt, 16, (void *)0x21);
	mtree_test_insert(mt, 36, (void *)0x49);
	mtree_test_store(mt, 67, (void *)0x87);
	mtree_test_store(mt, 6, (void *)0xd);
	mtree_test_insert(mt, 367, (void *)0x2df);
	mtree_test_insert(mt, 115, (void *)0xe7);
	mtree_test_store(mt, 0, (void *)0x1);
	mtree_test_store_range(mt, 1, 3, (void *)0x3);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 67167);
	mtree_test_insert_range(mt, 6, 47, (void *)0xd);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_insert_range(mt, 1, 67, (void *)0x3);
	mtree_test_load(mt, 67);
	mtree_test_insert(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 67167);
	mtree_destroy(mt);

	/*
	 * 9. spanning store to the end of data caused an invalid metadata
	 * length which resulted in a crash eventually.
	 * Fix by checking if there is a value in pivot before incrementing the
	 * metadata end in mab_mas_cp().  To ensure this doesn't happen again,
	 * abstract the two locations this happens into a function called
	 * mas_leaf_set_meta().
	 */
	mt_init_flags(mt, 0);
	mtree_test_insert(mt, 21, (void *)0x2b);
	mtree_test_insert(mt, 12, (void *)0x19);
	mtree_test_insert(mt, 6, (void *)0xd);
	mtree_test_insert(mt, 8, (void *)0x11);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, 91, (void *)0xb7);
	mtree_test_insert(mt, 18, (void *)0x25);
	mtree_test_insert(mt, 81, (void *)0xa3);
	mtree_test_store_range(mt, 0, 128, (void *)0x1);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_erase(mt, 8);
	mtree_test_insert(mt, 11, (void *)0x17);
	mtree_test_insert(mt, 8, (void *)0x11);
	mtree_test_insert(mt, 21, (void *)0x2b);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, ULONG_MAX - 10, (void *)0xffffffffffffffeb);
	mtree_test_erase(mt, ULONG_MAX - 10);
	mtree_test_store_range(mt, 0, 281, (void *)0x1);
	mtree_test_erase(mt, 2);
	mtree_test_insert(mt, 1211, (void *)0x977);
	mtree_test_insert(mt, 111, (void *)0xdf);
	mtree_test_insert(mt, 13, (void *)0x1b);
	mtree_test_insert(mt, 211, (void *)0x1a7);
	mtree_test_insert(mt, 11, (void *)0x17);
	mtree_test_insert(mt, 5, (void *)0xb);
	mtree_test_insert(mt, 1218, (void *)0x985);
	mtree_test_insert(mt, 61, (void *)0x7b);
	mtree_test_store(mt, 1, (void *)0x3);
	mtree_test_insert(mt, 121, (void *)0xf3);
	mtree_test_insert(mt, 8, (void *)0x11);
	mtree_test_insert(mt, 21, (void *)0x2b);
	mtree_test_insert(mt, 2, (void *)0x5);
	mtree_test_insert(mt, ULONG_MAX - 10, (void *)0xffffffffffffffeb);
	mtree_test_erase(mt, ULONG_MAX - 10);
}

static noinline void __init check_bnode_min_spanning(struct maple_tree *mt)
{
	int i = 50;
	MA_STATE(mas, mt, 0, 0);

	mt_set_non_kernel(9999);
	mas_lock(&mas);
	do {
		mas_set_range(&mas, i*10, i*10+9);
		mas_store(&mas, check_bnode_min_spanning);
	} while (i--);

	mas_set_range(&mas, 240, 509);
	mas_store(&mas, NULL);
	mas_unlock(&mas);
	mas_destroy(&mas);
	mt_set_non_kernel(0);
}

static noinline void __init check_empty_area_window(struct maple_tree *mt)
{
	unsigned long i, nr_entries = 20;
	MA_STATE(mas, mt, 0, 0);

	for (i = 1; i <= nr_entries; i++)
		mtree_store_range(mt, i*10, i*10 + 9,
				  xa_mk_value(i), GFP_KERNEL);

	/* Create another hole besides the one at 0 */
	mtree_store_range(mt, 160, 169, NULL, GFP_KERNEL);

	/* Check lower bounds that don't fit */
	rcu_read_lock();
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 5, 90, 10) != -EBUSY);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 6, 90, 5) != -EBUSY);

	/* Check lower bound that does fit */
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 5, 90, 5) != 0);
	MT_BUG_ON(mt, mas.index != 5);
	MT_BUG_ON(mt, mas.last != 9);
	rcu_read_unlock();

	/* Check one gap that doesn't fit and one that does */
	rcu_read_lock();
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 5, 217, 9) != 0);
	MT_BUG_ON(mt, mas.index != 161);
	MT_BUG_ON(mt, mas.last != 169);

	/* Check one gap that does fit above the min */
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 100, 218, 3) != 0);
	MT_BUG_ON(mt, mas.index != 216);
	MT_BUG_ON(mt, mas.last != 218);

	/* Check size that doesn't fit any gap */
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 100, 218, 16) != -EBUSY);

	/*
	 * Check size that doesn't fit the lower end of the window but
	 * does fit the gap
	 */
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 167, 200, 4) != -EBUSY);

	/*
	 * Check size that doesn't fit the upper end of the window but
	 * does fit the gap
	 */
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 100, 162, 4) != -EBUSY);

	/* Check mas_empty_area forward */
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 9) != 0);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 8);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 4) != 0);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 3);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 11) != -EBUSY);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 5, 100, 6) != -EBUSY);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 8, 10) != -EINVAL);

	mas_reset(&mas);
	mas_empty_area(&mas, 100, 165, 3);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 100, 163, 6) != -EBUSY);
	rcu_read_unlock();
}

static noinline void __init check_empty_area_fill(struct maple_tree *mt)
{
	const unsigned long max = 0x25D78000;
	unsigned long size;
	int loop, shift;
	MA_STATE(mas, mt, 0, 0);

	mt_set_non_kernel(99999);
	for (shift = 12; shift <= 16; shift++) {
		loop = 5000;
		size = 1 << shift;
		while (loop--) {
			mas_set(&mas, 0);
			mas_lock(&mas);
			MT_BUG_ON(mt, mas_empty_area(&mas, 0, max, size) != 0);
			MT_BUG_ON(mt, mas.last != mas.index + size - 1);
			mas_store_gfp(&mas, (void *)size, GFP_KERNEL);
			mas_unlock(&mas);
			mas_reset(&mas);
		}
	}

	/* No space left. */
	size = 0x1000;
	rcu_read_lock();
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, max, size) != -EBUSY);
	rcu_read_unlock();

	/* Fill a depth 3 node to the maximum */
	for (unsigned long i = 629440511; i <= 629440800; i += 6)
		mtree_store_range(mt, i, i + 5, (void *)i, GFP_KERNEL);
	/* Make space in the second-last depth 4 node */
	mtree_erase(mt, 631668735);
	/* Make space in the last depth 4 node */
	mtree_erase(mt, 629506047);
	mas_reset(&mas);
	/* Search from just after the gap in the second-last depth 4 */
	rcu_read_lock();
	MT_BUG_ON(mt, mas_empty_area(&mas, 629506048, 690000000, 0x5000) != 0);
	rcu_read_unlock();
	mt_set_non_kernel(0);
}

/*
 * Check MAS_START, MAS_PAUSE, active (implied), and MAS_NONE transitions.
 *
 * The table below shows the single entry tree (0-0 pointer) and normal tree
 * with nodes.
 *
 * Function	ENTRY	Start		Result		index & last
 *     ┬          ┬       ┬               ┬                ┬
 *     │          │       │               │                └─ the final range
 *     │          │       │               └─ The node value after execution
 *     │          │       └─ The node value before execution
 *     │          └─ If the entry exists or does not exists (DNE)
 *     └─ The function name
 *
 * Function	ENTRY	Start		Result		index & last
 * mas_next()
 *  - after last
 *			Single entry tree at 0-0
 *			------------------------
 *		DNE	MAS_START	MAS_NONE	1 - oo
 *		DNE	MAS_PAUSE	MAS_NONE	1 - oo
 *		DNE	MAS_ROOT	MAS_NONE	1 - oo
 *			when index = 0
 *		DNE	MAS_NONE	MAS_ROOT	0
 *			when index > 0
 *		DNE	MAS_NONE	MAS_NONE	1 - oo
 *
 *			Normal tree
 *			-----------
 *		exists	MAS_START	active		range
 *		DNE	MAS_START	active		set to last range
 *		exists	MAS_PAUSE	active		range
 *		DNE	MAS_PAUSE	active		set to last range
 *		exists	MAS_NONE	active		range
 *		exists	active		active		range
 *		DNE	active		active		set to last range
 *		ERANGE	active		MAS_OVERFLOW	last range
 *
 * Function	ENTRY	Start		Result		index & last
 * mas_prev()
 * - before index
 *			Single entry tree at 0-0
 *			------------------------
 *				if index > 0
 *		exists	MAS_START	MAS_ROOT	0
 *		exists	MAS_PAUSE	MAS_ROOT	0
 *		exists	MAS_NONE	MAS_ROOT	0
 *
 *				if index == 0
 *		DNE	MAS_START	MAS_NONE	0
 *		DNE	MAS_PAUSE	MAS_NONE	0
 *		DNE	MAS_NONE	MAS_NONE	0
 *		DNE	MAS_ROOT	MAS_NONE	0
 *
 *			Normal tree
 *			-----------
 *		exists	MAS_START	active		range
 *		DNE	MAS_START	active		set to min
 *		exists	MAS_PAUSE	active		range
 *		DNE	MAS_PAUSE	active		set to min
 *		exists	MAS_NONE	active		range
 *		DNE	MAS_NONE	MAS_NONE	set to min
 *		any	MAS_ROOT	MAS_NONE	0
 *		exists	active		active		range
 *		DNE	active		active		last range
 *		ERANGE	active		MAS_UNDERFLOW	last range
 *
 * Function	ENTRY	Start		Result		index & last
 * mas_find()
 *  - at index or next
 *			Single entry tree at 0-0
 *			------------------------
 *				if index >  0
 *		DNE	MAS_START	MAS_NONE	0
 *		DNE	MAS_PAUSE	MAS_NONE	0
 *		DNE	MAS_ROOT	MAS_NONE	0
 *		DNE	MAS_NONE	MAS_NONE	1
 *				if index ==  0
 *		exists	MAS_START	MAS_ROOT	0
 *		exists	MAS_PAUSE	MAS_ROOT	0
 *		exists	MAS_NONE	MAS_ROOT	0
 *
 *			Normal tree
 *			-----------
 *		exists	MAS_START	active		range
 *		DNE	MAS_START	active		set to max
 *		exists	MAS_PAUSE	active		range
 *		DNE	MAS_PAUSE	active		set to max
 *		exists	MAS_NONE	active		range (start at last)
 *		exists	active		active		range
 *		DNE	active		active		last range (max < last)
 *
 * Function	ENTRY	Start		Result		index & last
 * mas_find_rev()
 *  - at index or before
 *			Single entry tree at 0-0
 *			------------------------
 *				if index >  0
 *		exists	MAS_START	MAS_ROOT	0
 *		exists	MAS_PAUSE	MAS_ROOT	0
 *		exists	MAS_NONE	MAS_ROOT	0
 *				if index ==  0
 *		DNE	MAS_START	MAS_NONE	0
 *		DNE	MAS_PAUSE	MAS_NONE	0
 *		DNE	MAS_NONE	MAS_NONE	0
 *		DNE	MAS_ROOT	MAS_NONE	0
 *
 *			Normal tree
 *			-----------
 *		exists	MAS_START	active		range
 *		DNE	MAS_START	active		set to min
 *		exists	MAS_PAUSE	active		range
 *		DNE	MAS_PAUSE	active		set to min
 *		exists	MAS_NONE	active		range (start at index)
 *		exists	active		active		range
 *		DNE	active		active		last range (min > index)
 *
 * Function	ENTRY	Start		Result		index & last
 * mas_walk()
 * - Look up index
 *			Single entry tree at 0-0
 *			------------------------
 *				if index >  0
 *		DNE	MAS_START	MAS_ROOT	1 - oo
 *		DNE	MAS_PAUSE	MAS_ROOT	1 - oo
 *		DNE	MAS_NONE	MAS_ROOT	1 - oo
 *		DNE	MAS_ROOT	MAS_ROOT	1 - oo
 *				if index ==  0
 *		exists	MAS_START	MAS_ROOT	0
 *		exists	MAS_PAUSE	MAS_ROOT	0
 *		exists	MAS_NONE	MAS_ROOT	0
 *		exists	MAS_ROOT	MAS_ROOT	0
 *
 *			Normal tree
 *			-----------
 *		exists	MAS_START	active		range
 *		DNE	MAS_START	active		range of NULL
 *		exists	MAS_PAUSE	active		range
 *		DNE	MAS_PAUSE	active		range of NULL
 *		exists	MAS_NONE	active		range
 *		DNE	MAS_NONE	active		range of NULL
 *		exists	active		active		range
 *		DNE	active		active		range of NULL
 */

static noinline void __init check_state_handling(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, 0);
	void *entry, *ptr = (void *) 0x1234500;
	void *ptr2 = &ptr;
	void *ptr3 = &ptr2;
	unsigned long index;

	/* Check MAS_ROOT First */
	mtree_store_range(mt, 0, 0, ptr, GFP_KERNEL);

	mas_lock(&mas);
	/* prev: Start -> underflow*/
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_underflow);

	/* prev: Start -> root */
	mas_set(&mas, 10);
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* prev: pause -> root */
	mas_set(&mas, 10);
	mas_pause(&mas);
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* next: start -> none */
	mas_set(&mas, 0);
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* next: start -> none*/
	mas_set(&mas, 10);
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* find: start -> root */
	mas_set(&mas, 0);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* find: root -> none */
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* find: none -> none */
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* find: start -> none */
	mas_set(&mas, 10);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* find_rev: none -> root */
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* find_rev: start -> root */
	mas_set(&mas, 0);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* find_rev: root -> none */
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* find_rev: none -> none */
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* find_rev: start -> root */
	mas_set(&mas, 10);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* walk: start -> none */
	mas_set(&mas, 10);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* walk: pause -> none*/
	mas_set(&mas, 10);
	mas_pause(&mas);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* walk: none -> none */
	mas.index = mas.last = 10;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* walk: none -> none */
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* walk: start -> root */
	mas_set(&mas, 0);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* walk: pause -> root */
	mas_set(&mas, 0);
	mas_pause(&mas);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* walk: none -> root */
	mas.status = ma_none;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* walk: root -> root */
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	/* walk: root -> none */
	mas_set(&mas, 10);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	MT_BUG_ON(mt, mas.status != ma_none);

	/* walk: none -> root */
	mas.index = mas.last = 0;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	MT_BUG_ON(mt, mas.status != ma_root);

	mas_unlock(&mas);

	/* Check when there is an actual node */
	mtree_store_range(mt, 0, 0, NULL, GFP_KERNEL);
	mtree_store_range(mt, 0x1000, 0x1500, ptr, GFP_KERNEL);
	mtree_store_range(mt, 0x2000, 0x2500, ptr2, GFP_KERNEL);
	mtree_store_range(mt, 0x3000, 0x3500, ptr3, GFP_KERNEL);

	mas_lock(&mas);

	/* next: start ->active */
	mas_set(&mas, 0);
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* next: pause ->active */
	mas_set(&mas, 0);
	mas_pause(&mas);
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* next: none ->active */
	mas.index = mas.last = 0;
	mas.offset = 0;
	mas.status = ma_none;
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* next:active ->active (spanning limit) */
	entry = mas_next(&mas, 0x2100);
	MT_BUG_ON(mt, entry != ptr2);
	MT_BUG_ON(mt, mas.index != 0x2000);
	MT_BUG_ON(mt, mas.last != 0x2500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* next:active -> overflow (limit reached) beyond data */
	entry = mas_next(&mas, 0x2999);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x2501);
	MT_BUG_ON(mt, mas.last != 0x2fff);
	MT_BUG_ON(mt, !mas_is_overflow(&mas));

	/* next:overflow -> active (limit changed) */
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr3);
	MT_BUG_ON(mt, mas.index != 0x3000);
	MT_BUG_ON(mt, mas.last != 0x3500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* next:active ->  overflow (limit reached) */
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x3501);
	MT_BUG_ON(mt, mas.last != mas_tree_max(&mas));
	MT_BUG_ON(mt, !mas_is_overflow(&mas));

	/* next:overflow -> overflow  */
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x3501);
	MT_BUG_ON(mt, mas.last != mas_tree_max(&mas));
	MT_BUG_ON(mt, !mas_is_overflow(&mas));

	/* prev:overflow -> active  */
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr3);
	MT_BUG_ON(mt, mas.index != 0x3000);
	MT_BUG_ON(mt, mas.last != 0x3500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* next: none -> active, skip value at location */
	mas_set(&mas, 0);
	entry = mas_next(&mas, ULONG_MAX);
	mas.status = ma_none;
	mas.offset = 0;
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr2);
	MT_BUG_ON(mt, mas.index != 0x2000);
	MT_BUG_ON(mt, mas.last != 0x2500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* prev:active ->active */
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* prev:active -> underflow (span limit) */
	mas_next(&mas, ULONG_MAX);
	entry = mas_prev(&mas, 0x1200);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas)); /* spanning limit */
	entry = mas_prev(&mas, 0x1200); /* underflow */
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* prev:underflow -> underflow (lower limit) spanning end range */
	entry = mas_prev(&mas, 0x0100);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0x0FFF);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* prev:underflow -> underflow */
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0x0FFF);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* prev:underflow -> underflow */
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0x0FFF);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* next:underflow -> active */
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* prev:first value -> underflow */
	entry = mas_prev(&mas, 0x1000);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* find:underflow -> first value */
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* prev: pause ->active */
	mas_set(&mas, 0x3600);
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr3);
	mas_pause(&mas);
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr2);
	MT_BUG_ON(mt, mas.index != 0x2000);
	MT_BUG_ON(mt, mas.last != 0x2500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* prev:active -> underflow spanning min */
	entry = mas_prev(&mas, 0x1600);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1501);
	MT_BUG_ON(mt, mas.last != 0x1FFF);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* prev: active ->active, continue */
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find: start ->active */
	mas_set(&mas, 0);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find: pause ->active */
	mas_set(&mas, 0);
	mas_pause(&mas);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find: start ->active on value */
	mas_set(&mas, 1200);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find:active ->active */
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != ptr2);
	MT_BUG_ON(mt, mas.index != 0x2000);
	MT_BUG_ON(mt, mas.last != 0x2500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find:active -> active (NULL)*/
	entry = mas_find(&mas, 0x2700);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x2501);
	MT_BUG_ON(mt, mas.last != 0x2FFF);
	MAS_BUG_ON(&mas, !mas_is_active(&mas));

	/* find: overflow ->active */
	entry = mas_find(&mas, 0x5000);
	MT_BUG_ON(mt, entry != ptr3);
	MT_BUG_ON(mt, mas.index != 0x3000);
	MT_BUG_ON(mt, mas.last != 0x3500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find:active -> active (NULL) end*/
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x3501);
	MT_BUG_ON(mt, mas.last != mas_tree_max(&mas));
	MAS_BUG_ON(&mas, !mas_is_active(&mas));

	/* find_rev: active (END) ->active */
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr3);
	MT_BUG_ON(mt, mas.index != 0x3000);
	MT_BUG_ON(mt, mas.last != 0x3500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find_rev:active ->active */
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr2);
	MT_BUG_ON(mt, mas.index != 0x2000);
	MT_BUG_ON(mt, mas.last != 0x2500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find_rev: pause ->active */
	mas_pause(&mas);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* find_rev:active -> underflow */
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0x0FFF);
	MT_BUG_ON(mt, !mas_is_underflow(&mas));

	/* find_rev: start ->active */
	mas_set(&mas, 0x1200);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk start ->active */
	mas_set(&mas, 0x1200);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk start ->active */
	mas_set(&mas, 0x1600);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1501);
	MT_BUG_ON(mt, mas.last != 0x1fff);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk pause ->active */
	mas_set(&mas, 0x1200);
	mas_pause(&mas);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk pause -> active */
	mas_set(&mas, 0x1600);
	mas_pause(&mas);
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1501);
	MT_BUG_ON(mt, mas.last != 0x1fff);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk none -> active */
	mas_set(&mas, 0x1200);
	mas.status = ma_none;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk none -> active */
	mas_set(&mas, 0x1600);
	mas.status = ma_none;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1501);
	MT_BUG_ON(mt, mas.last != 0x1fff);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk active -> active */
	mas.index = 0x1200;
	mas.last = 0x1200;
	mas.offset = 0;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.index != 0x1000);
	MT_BUG_ON(mt, mas.last != 0x1500);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	/* mas_walk active -> active */
	mas.index = 0x1600;
	mas.last = 0x1600;
	entry = mas_walk(&mas);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.index != 0x1501);
	MT_BUG_ON(mt, mas.last != 0x1fff);
	MT_BUG_ON(mt, !mas_is_active(&mas));

	mas_unlock(&mas);
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	mas_lock(&mas);
	for (int count = 0; count < 30; count++) {
		mas_set(&mas, count);
		mas_store_gfp(&mas, xa_mk_value(count), GFP_KERNEL);
	}

	/* Ensure mas_find works with MA_UNDERFLOW */
	mas_set(&mas, 0);
	entry = mas_walk(&mas);
	mas_set(&mas, 0);
	mas_prev(&mas, 0);
	MT_BUG_ON(mt, mas.status != ma_underflow);
	MT_BUG_ON(mt, mas_find(&mas, ULONG_MAX) != entry);

	/* Restore active on mas_next */
	entry = mas_next(&mas, ULONG_MAX);
	index = mas.index;
	mas_prev(&mas, index);
	MT_BUG_ON(mt, mas.status != ma_underflow);
	MT_BUG_ON(mt, mas_next(&mas, ULONG_MAX) != entry);

	/* Ensure overflow -> active works */
	mas_prev(&mas, 0);
	mas_next(&mas, index - 1);
	MT_BUG_ON(mt, mas.status != ma_overflow);
	MT_BUG_ON(mt, mas_next(&mas, ULONG_MAX) != entry);

	mas_unlock(&mas);
}

static noinline void __init alloc_cyclic_testing(struct maple_tree *mt)
{
	unsigned long location;
	unsigned long next;
	u64 location64, next64, hi = (u64)U32_MAX + 1;
	int ret = 0;
	MA_STATE(mas, mt, 0, 0);

	next64 = 0;
	mtree_lock(mt);
	for (int i = 0; i < 100; i++) {
		mas_alloc_cyclic(&mas, &location64, mt, 2, ULONG_MAX, &next64,
				 GFP_KERNEL);
		MAS_BUG_ON(&mas, i != location64 - 2);
		MAS_BUG_ON(&mas, mas.index != location64);
		MAS_BUG_ON(&mas, mas.last != location64);
		MAS_BUG_ON(&mas, i != next64 - 3);
	}

	mtree_unlock(mt);
	mtree_destroy(mt);
	next = 0;
	for (int i = 0; i < 100; i++) {
		mtree_alloc_cyclic(mt, &location, mt, 2, ULONG_MAX, &next, GFP_KERNEL);
		MT_BUG_ON(mt, i != location - 2);
		MT_BUG_ON(mt, i != next - 3);
		MT_BUG_ON(mt, mtree_load(mt, location) != mt);
	}

	mtree_destroy(mt);

	/*
	 * Issue with reverse search was discovered
	 * https://lore.kernel.org/all/20241216060600.287B4C4CED0@smtp.kernel.org/
	 * Exhausting the allocation area and forcing the search to wrap needs a
	 * mas_reset() in mas_alloc_cyclic().
	 */
	next = 0;
	for (int i = 0; i < 1023; i++) {
		mtree_alloc_cyclic(mt, &location, mt, 2, 1024, &next, GFP_KERNEL);
		MT_BUG_ON(mt, i != location - 2);
		MT_BUG_ON(mt, i != next - 3);
		MT_BUG_ON(mt, mtree_load(mt, location) != mt);
	}
	mtree_erase(mt, 123);
	MT_BUG_ON(mt, mtree_load(mt, 123) != NULL);
	mtree_alloc_cyclic(mt, &location, mt, 2, 1024, &next, GFP_KERNEL);
	MT_BUG_ON(mt, 123 != location);
	MT_BUG_ON(mt, 124 != next);
	MT_BUG_ON(mt, mtree_load(mt, location) != mt);
	mtree_erase(mt, 100);
	mtree_alloc_cyclic(mt, &location, mt, 2, 1024, &next, GFP_KERNEL);
	MT_BUG_ON(mt, 100 != location);
	MT_BUG_ON(mt, 101 != next);
	MT_BUG_ON(mt, mtree_load(mt, location) != mt);
	mtree_destroy(mt);

	/* Overflow test */
	next = ULONG_MAX - 1;
	ret = mtree_alloc_cyclic(mt, &location, mt, 2, ULONG_MAX, &next, GFP_KERNEL);
	MT_BUG_ON(mt, ret != 0);
	ret = mtree_alloc_cyclic(mt, &location, mt, 2, ULONG_MAX, &next, GFP_KERNEL);
	MT_BUG_ON(mt, ret != 0);
	ret = mtree_alloc_cyclic(mt, &location, mt, 2, ULONG_MAX, &next, GFP_KERNEL);
	MT_BUG_ON(mt, ret != 1);

	/* A range across the 4G seam: the second allocation promotes the tree. */
	mtree_destroy(mt);
	next64 = hi - 1;
	for (int i = 0; i < 4; i++) {
		ret = mtree_alloc_cyclic_u64(mt, &location64, mt, hi - 1, hi + 2,
					     &next64, GFP_KERNEL);
		MT_BUG_ON(mt, ret != 0);
		MT_BUG_ON(mt, location64 != hi - 1 + i);
		MT_BUG_ON(mt, mtree_load_u64(mt, location64) != mt);
	}
	ret = mtree_alloc_cyclic_u64(mt, &location64, mt, hi - 1, hi + 2, &next64,
				     GFP_KERNEL);
	MT_BUG_ON(mt, ret != -EBUSY);
	mtree_erase_u64(mt, U32_MAX);
	ret = mtree_alloc_cyclic_u64(mt, &location64, mt, hi - 1, hi + 2, &next64,
				     GFP_KERNEL);
	MT_BUG_ON(mt, ret != 1);
	MT_BUG_ON(mt, location64 != U32_MAX);
	mt_validate(mt);

	/* Wrapping next to 0 at U64_MAX with range_lo == 0 while reusing mas. */
	mtree_destroy(mt);
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 2, 10, xa_mk_value(1),
					    GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 20, U64_MAX - 2,
					    xa_mk_value(2), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, U64_MAX - 1, U64_MAX - 1,
					    xa_mk_value(3), GFP_KERNEL));
	next64 = U64_MAX - 1;
	mas_reset(&mas);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &location64, xa_mk_value(4), 0,
				       U64_MAX, &next64, GFP_KERNEL) != 0);
	MT_BUG_ON(mt, location64 != U64_MAX || next64 != 0);
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &location64, xa_mk_value(5), 0,
				       U64_MAX, &next64, GFP_KERNEL) != 1);
	MT_BUG_ON(mt, location64 != 0 || next64 != 1);
	mtree_unlock(mt);
	mt_validate(mt);
}

/*
 * A reader that restarts after its leaf died may find a tree without nodes:
 * emptied, or emptied and then given a single entry at 0.  Each case starts
 * from a tree with nodes, built by check_seq().  The stores run while the
 * reader holds rcu_read_lock, so they use GFP_ATOMIC.
 */
static noinline void __init check_restart_no_node(struct maple_tree *mt)
{
	void *ptr = xa_mk_value(1234);
	void *entry;
	MA_STATE(mas, mt, 0, 0);

	MT_BUG_ON(mt, !mtree_empty(mt));
	mt_set_non_kernel(99999);

	/* find: the tree is emptied */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, 0);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != xa_mk_value(0));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* next: the tree is emptied */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, 0);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != xa_mk_value(0));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	entry = mas_next(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* find: the tree is emptied, then holds one entry at 0 */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, 0);
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != xa_mk_value(0));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	MT_BUG_ON(mt, mtree_store(mt, 0, ptr, GFP_ATOMIC));
	entry = mas_find(&mas, ULONG_MAX);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);
	MT_BUG_ON(mt, mas.index != 1);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* find_rev: the tree is emptied */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, ULONG_MAX);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(100));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != ULONG_MAX);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_none);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* prev: the tree is emptied, then holds one entry at 0 */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, ULONG_MAX);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(100));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	MT_BUG_ON(mt, mtree_store(mt, 0, ptr, GFP_ATOMIC));
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != ptr);
	MT_BUG_ON(mt, mas.status != ma_root);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* find_rev: the entry at 0 is below the minimum */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, ULONG_MAX);
	entry = mas_find_rev(&mas, 1);
	MT_BUG_ON(mt, entry != xa_mk_value(100));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	MT_BUG_ON(mt, mtree_store(mt, 0, ptr, GFP_ATOMIC));
	entry = mas_find_rev(&mas, 1);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_root);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* find_rev: the reader is at 0 when the tree gets one entry at 0 */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, 0);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(0));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	MT_BUG_ON(mt, mtree_store(mt, 0, ptr, GFP_ATOMIC));
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_root);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();

	/* find_range_rev: the reader is at 0 when the tree gets one entry at 0 */
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	check_seq(mt, 100, false);
	rcu_read_lock();
	mas_set(&mas, 0);
	entry = mas_find_range_rev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(0));
	MT_BUG_ON(mt, mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_ATOMIC));
	MT_BUG_ON(mt, mtree_store(mt, 0, ptr, GFP_ATOMIC));
	entry = mas_find_range_rev(&mas, 0);
	MT_BUG_ON(mt, entry != NULL);
	MT_BUG_ON(mt, mas.status != ma_root);
	MT_BUG_ON(mt, mas.index != 0);
	MT_BUG_ON(mt, mas.last != 0);
	rcu_read_unlock();
	mtree_destroy(mt);
	rcu_barrier();
	mt_set_non_kernel(0);
}

/* Reverse gap search over [0, U64_MAX] reaching below root slot 0. */
static noinline void __init check_rev_gap_first(struct maple_tree *mt)
{
	u64 top = U64_MAX - 4096, size = 1ULL << 60, i;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i < 2000; i++)
		MT_BUG_ON(mt, mtree_store_u64(mt, top + i * 2, xa_mk_value(i),
					      GFP_KERNEL));

	mtree_lock(mt);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, U64_MAX, size));
	MT_BUG_ON(mt, mas.last != top - 1);
	MT_BUG_ON(mt, mas.index != top - size);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, U64_MAX, size));
	MT_BUG_ON(mt, mas.index != 0);
	mtree_unlock(mt);
}

static noinline void __init check_empty_area_rev_resume(struct maple_tree *mt,
							unsigned int flags)
{
	MA_STATE(mas, mt, 0, 0);
	u64 hi = (u64)U32_MAX + 1;
	u64 loc, next;
	int i;

	mt_init_flags(mt, flags);
	for (i = 0; i < 120; i++) {
		if (i == 5 || i == 31)
			continue;
		MT_BUG_ON(mt, mtree_store(mt, i * 2, xa_mk_value(i + 1),
					  GFP_KERNEL));
	}
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, 62, 1) != 0);
	MT_BUG_ON(mt, mas.index != 62 || mas.last != 62);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, mas.index - 1, 1) != 0);
	MT_BUG_ON(mt, mas.index != 61 || mas.last != 61);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	for (i = 0; i < 60; i++)
		MT_BUG_ON(mt, mtree_store(mt, i * 2, xa_mk_value(i + 1),
					  GFP_KERNEL));
	mas_reset(&mas);
	mas_set(&mas, 10);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(6));
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, 9, 1) != 0);
	MT_BUG_ON(mt, mas.index != 9 || mas.last != 9);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	MT_BUG_ON(mt, mtree_store_range(mt, 2, 10, xa_mk_value(1),
					GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range(mt, 20, 30, xa_mk_value(2),
					GFP_KERNEL));
	mas_reset(&mas);
	mas_set(&mas, 2);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(1));
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, hi + 256, hi + 512, 10) != 0);
	MT_BUG_ON(mt, mas.index != hi + 503 || mas.last != hi + 512);
	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(1));
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, 1, 1) != 0);
	MT_BUG_ON(mt, mas.index != 1 || mas.last != 1);

	mas_pause(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 1) != 0 || mas.index != 0);
	mas_pause(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, 100, 1) != 0 ||
		  mas.index != 100);
	mtree_unlock(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 0, 1, xa_mk_value(3),
					GFP_KERNEL));
	mtree_lock(mt);
	mas_set(&mas, hi);
	MT_BUG_ON(mt, mas_walk(&mas) || !mas_is_none(&mas));
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 1) != 0 ||
		  mas.index != 11);
	mas_set_err(&mas, -ENOMEM);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 1) != -ENOMEM);
	mas_set_err(&mas, -ENOMEM);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, 100, 1) != -ENOMEM);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	for (i = 0; i < 4; i++)
		MT_BUG_ON(mt, mtree_store_range(mt, 2 + i * 10, 6 + i * 10,
						xa_mk_value(i + 1),
						GFP_KERNEL));
	mas_reset(&mas);
	mas_set(&mas, 32);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(4));
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 20, 1) != 0 || mas.index != 0);
	mtree_unlock(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 0, 25, xa_mk_value(10),
					GFP_KERNEL));
	mas_reset(&mas);
	mas_set(&mas, 32);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(4));
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 20, 1) != -EBUSY);
	mas_reset(&mas);
	mas_set(&mas, 27);
	MT_BUG_ON(mt, !!mas_walk(&mas));
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, 60, 5) != 0);
	MT_BUG_ON(mt, mas.index != 56 || mas.last != 60);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 2, 10, xa_mk_value(1),
					    GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 20, U64_MAX - 2,
					    xa_mk_value(2), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, U64_MAX - 1, U64_MAX - 1,
					    xa_mk_value(3), GFP_KERNEL));
	next = U64_MAX - 1;
	mas_reset(&mas);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &loc, xa_mk_value(4), 0,
				       U64_MAX, &next, GFP_KERNEL) != 0);
	MT_BUG_ON(mt, loc != U64_MAX || next != 0);
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &loc, xa_mk_value(5), 0,
				       U64_MAX, &next, GFP_KERNEL) != 1);
	MT_BUG_ON(mt, loc != 0 || next != 1);
	mtree_unlock(mt);
	mt_validate(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	for (i = 0; i < 40; i++)
		MT_BUG_ON(mt, mtree_store_range(mt, 100 + i * 10,
						100 + i * 10 + 4,
						xa_mk_value(i + 1),
						GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 1000, U64_MAX - 2,
					    xa_mk_value(900), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, U64_MAX - 1, U64_MAX - 1,
					    xa_mk_value(901), GFP_KERNEL));
	next = U64_MAX - 1;
	mas_reset(&mas);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &loc, xa_mk_value(902), 0,
				       U64_MAX, &next, GFP_KERNEL) != 0);
	MT_BUG_ON(mt, loc != U64_MAX || next != 0);
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &loc, xa_mk_value(903), 0,
				       U64_MAX, &next, GFP_KERNEL) != 1);
	MT_BUG_ON(mt, loc != 0 || next != 1);
	mtree_unlock(mt);
	mt_validate(mt);
	mtree_destroy(mt);
}

static noinline void __init check_store_root_status(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, 0);
	void *entry, *old;
	int count = 0;

	mt_init_flags(mt, 0);
	mtree_lock(mt);

	old = mas_store(&mas, xa_mk_value(7));
	MT_BUG_ON(mt, old != NULL || mas.status != ma_root);
	MT_BUG_ON(mt, mas.index != 0 || mas.last != 0);

	mas_set(&mas, 0);
	mas_for_each(&mas, entry, ULONG_MAX) {
		count++;
		MT_BUG_ON(mt, count > 1 || entry != xa_mk_value(7));
		old = mas_store(&mas, xa_mk_value(42));
		MT_BUG_ON(mt, old != entry || mas.status != ma_root);
	}
	MT_BUG_ON(mt, count != 1);
	MT_BUG_ON(mt, mtree_load(mt, 0) != xa_mk_value(42));

	mas_set(&mas, 0);
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(42));
	old = mas_store(&mas, xa_mk_value(99));
	MT_BUG_ON(mt, old != entry || mas.status != ma_root);
	MT_BUG_ON(mt, mas_find_rev(&mas, 0) != NULL);

	mas_set_range(&mas, 5, 10);
	MT_BUG_ON(mt, mas_store_gfp(&mas, NULL, GFP_KERNEL));
	MT_BUG_ON(mt, mas.status != ma_none);
	MT_BUG_ON(mt, mtree_load(mt, 0) != xa_mk_value(99));
	MT_BUG_ON(mt, mas_find_rev(&mas, 0) != xa_mk_value(99));

	mas_set(&mas, 0);
	old = mas_store(&mas, NULL);
	MT_BUG_ON(mt, old != xa_mk_value(99) || mas.status != ma_none);
	MT_BUG_ON(mt, !mtree_empty(mt));
	MT_BUG_ON(mt, mas_find(&mas, ULONG_MAX) != NULL);

	mtree_unlock(mt);
	mtree_destroy(mt);
}

static noinline void __init check_setup_and_marked_resume(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 0, 0);
	void *entry;
	int i;

	/* mas_find_rev() after pre-walk underflow and overflow. */
	mt_init_flags(mt, 0);
	MT_BUG_ON(mt, mtree_store(mt, 0, xa_mk_value(7), GFP_KERNEL));
	mtree_lock(mt);
	mas_set(&mas, 5);
	MT_BUG_ON(mt, mas_prev(&mas, 2) != NULL || !mas_is_underflow(&mas));
	MT_BUG_ON(mt, mas_find_rev(&mas, 0) != xa_mk_value(7));
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, 0);
	MT_BUG_ON(mt, mtree_store_range(mt, 10, 20, xa_mk_value(1),
					GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range(mt, 30, 40, xa_mk_value(2),
					GFP_KERNEL));
	mtree_lock(mt);

	mas_set(&mas, 35);
	MT_BUG_ON(mt, mas_next(&mas, 20) != NULL || !mas_is_overflow(&mas));
	MT_BUG_ON(mt, mas_find_rev(&mas, 0) != xa_mk_value(2));

	mas_set(&mas, 35);
	MT_BUG_ON(mt, mas_prev(&mas, 35) != NULL || !mas_is_underflow(&mas));
	MT_BUG_ON(mt, mas_find_rev(&mas, 0) != xa_mk_value(1));

	/* mas_next() after pre-walk overflow with stale mas.end. */
	mas_set(&mas, 10);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(1));
	mas_reset(&mas);
	mas_set(&mas, 10);
	MT_BUG_ON(mt, mas_next(&mas, 5) != NULL || !mas_is_overflow(&mas));
	entry = mas_next(&mas, 100);
	MT_BUG_ON(mt, entry != xa_mk_value(2) || mas.index != 30 ||
		  mas.last != 40);

	mtree_unlock(mt);
	mtree_destroy(mt);

	/* Resume after mas_find_marked() and mas_find_marked_rev() bounds. */
	mt_init_flags(mt, MT_FLAGS_MARKS);
	for (i = 0; i < 120; i++)
		MT_BUG_ON(mt, mtree_store(mt, i * 2, xa_mk_value(i + 1),
					  GFP_KERNEL));
	MT_BUG_ON(mt, mtree_set_mark(mt, 2, MT_MARK_0));
	MT_BUG_ON(mt, mtree_set_mark(mt, 200, MT_MARK_0));

	mtree_lock(mt);

	/* Repeat & widened mas_find_marked() after internal-node overflow. */
	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	entry = mas_find_marked(&mas, 500, MT_MARK_0);
	MT_BUG_ON(mt, entry != xa_mk_value(101) || mas.index != 200);
	MT_BUG_ON(mt, mas_find_marked(&mas, 500, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	MT_BUG_ON(mt, mas_find_marked(&mas, 500, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));

	/* Internal-node overflow -> mas_next / mas_prev / mas_find*_rev. */
	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	entry = mas_next(&mas, 120);
	MT_BUG_ON(mt, entry != xa_mk_value(52) || mas.index != 102);

	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	entry = mas_prev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(51) || mas.index != 100);

	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	entry = mas_find_rev(&mas, 0);
	MT_BUG_ON(mt, entry != xa_mk_value(51) || mas.index != 100);

	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	entry = mas_find_marked_rev(&mas, 0, MT_MARK_0);
	MT_BUG_ON(mt, entry != xa_mk_value(2) || mas.index != 2);

	/* Same-leaf & cross-leaf leaf-level marked overflow. */
	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 6, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 6, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	MT_BUG_ON(mt, mas_find_marked(&mas, 6, MT_MARK_0) != NULL);
	entry = mas_next(&mas, 500);
	MT_BUG_ON(mt, entry != xa_mk_value(5) || mas.index != 8);

	mas_set(&mas, 2);
	MT_BUG_ON(mt, mas_find_marked(&mas, 196, MT_MARK_0) != xa_mk_value(2));
	MT_BUG_ON(mt, mas_find_marked(&mas, 196, MT_MARK_0) != NULL ||
		  !mas_is_overflow(&mas));
	MT_BUG_ON(mt, mas_find_marked(&mas, 196, MT_MARK_0) != NULL);
	entry = mas_find_marked(&mas, 500, MT_MARK_0);
	MT_BUG_ON(mt, entry != xa_mk_value(101) || mas.index != 200);

	/* Repeat & widened mas_find_marked_rev() + cross-leaf & transitions. */
	mas_set(&mas, 200);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) !=
		  xa_mk_value(101));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	entry = mas_find_marked_rev(&mas, 0, MT_MARK_0);
	MT_BUG_ON(mt, entry != xa_mk_value(2) || mas.index != 2);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 0, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 0, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));

	mas_set(&mas, 200);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) !=
		  xa_mk_value(101));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	entry = mas_prev(&mas, 80);
	MT_BUG_ON(mt, entry != xa_mk_value(50) || mas.index != 98);

	mas_set(&mas, 200);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) !=
		  xa_mk_value(101));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	entry = mas_find_rev(&mas, 80);
	MT_BUG_ON(mt, entry != xa_mk_value(50) || mas.index != 98);

	mas_set(&mas, 200);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) !=
		  xa_mk_value(101));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 100, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	entry = mas_next(&mas, 500);
	MT_BUG_ON(mt, entry != xa_mk_value(51) || mas.index != 100);

	mas_set(&mas, 200);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 6, MT_MARK_0) !=
		  xa_mk_value(101));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 6, MT_MARK_0) != NULL ||
		  !mas_is_underflow(&mas));
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 6, MT_MARK_0) != NULL);
	entry = mas_find_marked_rev(&mas, 0, MT_MARK_0);
	MT_BUG_ON(mt, entry != xa_mk_value(2) || mas.index != 2);

	mtree_unlock(mt);
	mtree_destroy(mt);
}

static noinline void __init check_rev_root_empty(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 5, 5);

	mt_init_flags(mt, 0);
	MT_BUG_ON(mt, mtree_store(mt, 0, xa_mk_value(7), GFP_KERNEL));
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_prev(&mas, 2) != NULL || !mas_is_underflow(&mas));
	mas_set(&mas, 5);
	MT_BUG_ON(mt, mas_find_rev(&mas, 2) != NULL || !mas_is_underflow(&mas));
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(7) || !mas_is_ptr(&mas));
	mas.index = 5;
	MT_BUG_ON(mt, mas_prev(&mas, 2) != NULL || !mas_is_underflow(&mas));
	/* Concurrent expansion of scalar root to a node must still find 0. */
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(7) || !mas_is_ptr(&mas));
	mtree_unlock(mt);
	MT_BUG_ON(mt, mtree_store(mt, 10, xa_mk_value(10), GFP_KERNEL));
	mtree_lock(mt);
	mas.index = 5;
	MT_BUG_ON(mt, mas_prev(&mas, 0) != xa_mk_value(7));
	MT_BUG_ON(mt, mas.index != 0 || mas.last != 0);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, 0);
	mas_reset(&mas);
	mas_set(&mas, 5);
	mtree_lock(mt);
	MT_BUG_ON(mt, mas_find_rev(&mas, 0) != NULL || !mas_is_none(&mas));
	mas_set(&mas, 5);
	MT_BUG_ON(mt, !!mas_find_rev(&mas, 2) || !mas_is_none(&mas));
	mtree_unlock(mt);
	mtree_destroy(mt);
}

static noinline void __init check_empty_area_resume(struct maple_tree *mt)
{
	unsigned long i;
	u64 loc, next = 0;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i < 1000; i++)
		mtree_store(mt, i * 2, xa_mk_value(i), GFP_KERNEL);

	mtree_lock(mt);
	for (i = 0; i < 1000; i++) {
		mas_set(&mas, i * 2);
		MT_BUG_ON(mt, mas_walk(&mas) != xa_mk_value(i));
		MT_BUG_ON(mt, mas_empty_area(&mas, i * 2 + 1, ULONG_MAX, 1));
		MT_BUG_ON(mt, mas.index != i * 2 + 1);
	}

	mas_reset(&mas);
	for (i = 0; i < 1000; i++) {
		MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &loc, xa_mk_value(i), 0, 1999,
					       &next, GFP_KERNEL));
		MT_BUG_ON(mt, loc != i * 2 + 1);
	}
	MT_BUG_ON(mt, mas_alloc_cyclic(&mas, &loc, mt, 0, 1999, &next,
				       GFP_KERNEL) != -EBUSY);
	mtree_unlock(mt);
}

/* The gap search on a regular tree goes by the NULL bits in the parents. */
static noinline void __init check_plain_gaps(struct maple_tree *mt)
{
	unsigned long i;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i < 2000; i++)
		mtree_store_range(mt, i * 10, i * 10 + 9, xa_mk_value(i),
				  GFP_KERNEL);
	mt_validate(mt);
	mtree_store_range(mt, 20000, ULONG_MAX, xa_mk_value(2000), GFP_KERNEL);
	mt_validate(mt);

	mas_lock(&mas);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, ULONG_MAX, 1) != -EBUSY);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, ULONG_MAX, 1) != -EBUSY);
	mas_unlock(&mas);

	mtree_store_range(mt, 10000, 10004, NULL, GFP_KERNEL);
	mt_validate(mt);
	mas_lock(&mas);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, ULONG_MAX, 5));
	MT_BUG_ON(mt, mas.index != 10000 || mas.last != 10004);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, ULONG_MAX, 5));
	MT_BUG_ON(mt, mas.index != 10000 || mas.last != 10004);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, ULONG_MAX, 6) != -EBUSY);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, ULONG_MAX, 6) != -EBUSY);
	mas_unlock(&mas);

	mtree_store_range(mt, 10000, 10004, xa_mk_value(1000), GFP_KERNEL);
	mt_validate(mt);
	mas_lock(&mas);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, ULONG_MAX, 1) != -EBUSY);
	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, 0, ULONG_MAX, 1) != -EBUSY);
	mas_unlock(&mas);
}

/*
 * The u64 API above U32_MAX, where the unsigned long calls cannot reach on
 * 32-bit.  @mt arrives as an allocation tree and leaves as a marks tree.
 */
static noinline void __init check_u64_api(struct maple_tree *mt)
{
	u64 base, index, start, next;
	unsigned long nr;
	void *entry;
	int ret;
	MA_STATE(mas, mt, 0, 0);

	base = (u64)U32_MAX + 1;
	MT_BUG_ON(mt, mtree_store_u64(mt, base, xa_mk_value(1), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, base + 10, base + 19,
					    xa_mk_value(2), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_insert_u64(mt, base + 5, xa_mk_value(3), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_insert_range_u64(mt, base + 10, base + 12,
					     xa_mk_value(4), GFP_KERNEL) != -EEXIST);
	MT_BUG_ON(mt, mtree_load_u64(mt, base) != xa_mk_value(1));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 15) != xa_mk_value(2));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 5) != xa_mk_value(3));

	index = base;
	entry = mt_find_u64(mt, &index, U64_MAX);
	MT_BUG_ON(mt, entry != xa_mk_value(1) || index != base + 1);
	entry = mt_find_after_u64(mt, &index, U64_MAX);
	MT_BUG_ON(mt, entry != xa_mk_value(3) || index != base + 6);
	nr = 0;
	index = 0;
	mt_for_each_u64(mt, entry, index, U64_MAX)
		nr++;
	MT_BUG_ON(mt, nr != 3);
	MT_BUG_ON(mt, mt_next_u64(mt, base, U64_MAX) != xa_mk_value(3));
	MT_BUG_ON(mt, mt_prev_u64(mt, base + 10, 0) != xa_mk_value(3));

	ret = mtree_alloc_range_u64(mt, &start, xa_mk_value(5), 3, base,
				    base + 100, GFP_KERNEL);
	MT_BUG_ON(mt, ret || start != base + 1);
	ret = mtree_alloc_rrange_u64(mt, &start, xa_mk_value(6), 3, base,
				     base + 100, GFP_KERNEL);
	MT_BUG_ON(mt, ret || start != base + 98);
	next = base + 20;
	ret = mtree_alloc_cyclic_u64(mt, &start, xa_mk_value(7), base,
				     base + 100, &next, GFP_KERNEL);
	MT_BUG_ON(mt, ret || start != base + 20 || next != base + 21);

	/* The advanced API with limits above U32_MAX. */
	mtree_lock(mt);
	mas_set(&mas, base + 4);
	MT_BUG_ON(mt, mas_find(&mas, U64_MAX) != xa_mk_value(3));
	MT_BUG_ON(mt, mas.index != base + 5);
	MT_BUG_ON(mt, mas_next(&mas, U64_MAX) != xa_mk_value(2));
	MT_BUG_ON(mt, mas.last != base + 19);
	MT_BUG_ON(mt, mas_prev(&mas, base) != xa_mk_value(3));
	mas_set(&mas, base + 50);
	MT_BUG_ON(mt, mas_find_rev(&mas, base) != xa_mk_value(7));
	MT_BUG_ON(mt, mas.index != base + 20);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, base, base + 100, 10));
	MT_BUG_ON(mt, mas.index != base + 21);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, base, base + 100, 10));
	MT_BUG_ON(mt, mas.last != base + 97);
	mas_reset(&mas);
	next = base + 30;
	ret = mas_alloc_cyclic(&mas, &start, xa_mk_value(9), base, base + 100,
			       &next, GFP_KERNEL);
	MT_BUG_ON(mt, ret || start != base + 30 || next != base + 31);
	mtree_unlock(mt);

	MT_BUG_ON(mt, mtree_erase_u64(mt, base + 15) != xa_mk_value(2));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 15) != NULL);
	mtree_destroy(mt);

	/*
	 * Promoting inserts and range allocations straddling the U32_MAX
	 * ceiling of a born-32 tree within its trailing NULL slot.
	 */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 0, 9, xa_mk_value(1), GFP_KERNEL));
	ret = mtree_alloc_range_u64(mt, &start, xa_mk_value(2), 20, base - 5,
				    base + 50, GFP_KERNEL);
	MT_BUG_ON(mt, ret || start != base - 5);
	MT_BUG_ON(mt, mtree_load_u64(mt, base - 5) != xa_mk_value(2));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 14) != xa_mk_value(2));
	mt_validate(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 0, 9, xa_mk_value(1), GFP_KERNEL));
	ret = mtree_alloc_rrange_u64(mt, &start, xa_mk_value(3), 20, 50,
				     base + 9, GFP_KERNEL);
	MT_BUG_ON(mt, ret || start != base - 10);
	MT_BUG_ON(mt, mtree_load_u64(mt, base - 10) != xa_mk_value(3));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 9) != xa_mk_value(3));
	mt_validate(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 0, 9, xa_mk_value(1), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range_u64(mt, 50, 59, xa_mk_value(2), GFP_KERNEL));
	/* Non-trailing NULL [10, 49] has [50, 59] before the ceiling: reject. */
	MT_BUG_ON(mt, mtree_insert_range_u64(mt, 20, base + 5, xa_mk_value(3),
					     GFP_KERNEL) != -EEXIST);
	MT_BUG_ON(mt, mtree_insert_range_u64(mt, 55, base + 5, xa_mk_value(3),
					     GFP_KERNEL) != -EEXIST);
	/* Trailing NULL [60, U32_MAX] joins the gap above the ceiling. */
	MT_BUG_ON(mt, mtree_insert_range_u64(mt, 60, base + 5, xa_mk_value(4),
					     GFP_KERNEL));
	MT_BUG_ON(mt, mtree_load_u64(mt, 60) != xa_mk_value(4));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 5) != xa_mk_value(4));
	mt_validate(mt);
	mtree_destroy(mt);

	/* Full-tree inserts on a non-empty height-1 tree must return -EEXIST. */
	mt_init_flags(mt, 0);
	MT_BUG_ON(mt, mtree_insert_range(mt, 5, 10, xa_mk_value(1),
					 GFP_KERNEL));
	MT_BUG_ON(mt, mtree_insert_range(mt, 0, U32_MAX, xa_mk_value(2),
					 GFP_KERNEL) != -EEXIST);
	MT_BUG_ON(mt, mtree_load(mt, 5) != xa_mk_value(1));
	mtree_destroy(mt);

	mt_init_flags(mt, 0);
	MT_BUG_ON(mt, mtree_insert_range_u64(mt, base, base + 5, xa_mk_value(1),
					     GFP_KERNEL));
	MT_BUG_ON(mt, mtree_insert_range_u64(mt, 0, U64_MAX, xa_mk_value(2),
					     GFP_KERNEL) != -EEXIST);
	MT_BUG_ON(mt, mtree_load_u64(mt, base) != xa_mk_value(1));
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_MARKS);
	MT_BUG_ON(mt, mtree_store_u64(mt, base + 3, xa_mk_value(8), GFP_KERNEL));
	mtree_set_mark_u64(mt, base + 3, MT_MARK_2);
	MT_BUG_ON(mt, !mtree_get_mark_u64(mt, base + 3, MT_MARK_2));
	MT_BUG_ON(mt, !mt_marked(mt, MT_MARK_2));
	index = 0;
	entry = mt_find_marked_u64(mt, &index, U64_MAX, MT_MARK_2);
	MT_BUG_ON(mt, entry != xa_mk_value(8) || index != base + 4);
	MT_BUG_ON(mt, mt_find_after_marked_u64(mt, &index, U64_MAX,
					       MT_MARK_2) != NULL);
	nr = 0;
	index = 0;
	mt_for_each_marked_u64(mt, entry, index, U64_MAX, MT_MARK_2)
		nr++;
	MT_BUG_ON(mt, nr != 1);
	mtree_clear_mark_u64(mt, base + 3, MT_MARK_2);
	MT_BUG_ON(mt, mtree_get_mark_u64(mt, base + 3, MT_MARK_2));
	MT_BUG_ON(mt, mt_marked(mt, MT_MARK_2));
	mtree_destroy(mt);

	/* Above-ceiling allocs reset @mas so U32_MAX entries stay visible. */
	mt_init_flags(mt, MT_FLAGS_ALLOC_RANGE);
	for (nr = 0; nr < 32; nr++)
		MT_BUG_ON(mt, mtree_store(mt, U32_MAX - 31 + nr,
					  xa_mk_value(nr + 1), GFP_KERNEL));
	mtree_lock(mt);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, base + 10, base + 50, 5));
	MT_BUG_ON(mt, mas.index != base + 10 || mas.last != base + 14);
	MT_BUG_ON(mt, !mas_is_start(&mas));
	MT_BUG_ON(mt, mas_prev(&mas, 0) != xa_mk_value(32));
	MT_BUG_ON(mt, mas.index != U32_MAX || mas.last != U32_MAX);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area_rev(&mas, base + 10, base + 50, 5));
	MT_BUG_ON(mt, mas.index != base + 46 || mas.last != base + 50);
	MT_BUG_ON(mt, !mas_is_start(&mas));
	MT_BUG_ON(mt, mas_prev(&mas, 0) != xa_mk_value(32));
	MT_BUG_ON(mt, mas.index != U32_MAX || mas.last != U32_MAX);

	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, base + 10, base + 50, 5));
	MT_BUG_ON(mt, mas_store_gfp(&mas, xa_mk_value(99), GFP_KERNEL));
	mtree_unlock(mt);
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 10) != xa_mk_value(99));
	MT_BUG_ON(mt, mtree_load_u64(mt, base + 14) != xa_mk_value(99));
	mt_validate(mt);
}

/*
 * Duplicate and destroy the tree under RCU at every upper-node fill level while
 * growing to height 4 along the right edge.
 */
static noinline void __init check_range64_in_rcu(struct maple_tree *mt)
{
	unsigned long i, grow = 0, dups = 0;
	unsigned char end, last_end = 0;
	struct maple_tree new;
	MA_STATE(mas, mt, 0, 0);

	MT_BUG_ON(mt, !mtree_empty(mt));
	mt_init_flags(mt, MT_FLAGS_USE_RCU);
	mt_init_flags(&new, MT_FLAGS_USE_RCU);

	for (i = 0; !grow || i < 2 * grow; i++) {
		MT_BUG_ON(mt, mtree_test_insert_range(mt, i * 10, i * 10 + 9,
						      xa_mk_value(i)));
		if (!grow && mt_height(mt) == 4)
			grow = i;

		mtree_lock(mt);
		mas_set(&mas, i * 10);
		mas_walk(&mas);
		end = mas.end;
		mtree_unlock(mt);
		if (end > last_end) {
			last_end = end;
			continue;
		}
		last_end = end;

		mt_set_non_kernel(UINT_MAX);
		MT_BUG_ON(mt, mtree_dup(mt, &new, GFP_ATOMIC));
		mt_set_non_kernel(0);
		mtree_destroy(&new);
		if (!(++dups % 64))
			rcu_barrier();
	}

	MT_BUG_ON(mt, mt_height(mt) < 4);
	mtree_destroy(mt);
	rcu_barrier();
}

#define MARKS_STRESS_LAST	16383

/* Check that mas_find_marked() matches mtree_get_mark() in order. */
static noinline void __init marks_consistency_check(struct maple_tree *mt)
{
	unsigned long expected, found, prev;
	void *entry;
	int mark;

	for (mark = 0; mark <= MT_MARK_MAX; mark++) {
		MA_STATE(mas, mt, 0, 0);

		expected = found = prev = 0;
		mtree_lock(mt);
		mas_for_each(&mas, entry, MARKS_STRESS_LAST) {
			bool marked = mtree_get_mark(mt, mas.index, mark);

			MT_BUG_ON(mt, marked != mtree_get_mark(mt, mas.last, mark));
			if (marked)
				expected++;
		}

		mas_set(&mas, 0);
		while ((entry = mas_find_marked(&mas, MARKS_STRESS_LAST, mark))) {
			MT_BUG_ON(mt, found && mas.index <= prev);
			MT_BUG_ON(mt, !mtree_get_mark(mt, mas.index, mark));
			prev = mas.index;
			found++;
		}
		mtree_unlock(mt);
		MT_BUG_ON(mt, found != expected);
	}
}

static noinline void __init marks_stress_testing(struct maple_tree *mt)
{
	unsigned long index, last, i;

	for (i = 0; i < 2048; i++) {
		index = i * 8;
		mtree_store_range(mt, index, index + 5, xa_mk_value(i),
				  GFP_KERNEL);
		mtree_set_mark(mt, index, i & MT_MARK_MAX);
		if (i & BIT(1))
			mtree_set_mark(mt, index, (i + 5) & MT_MARK_MAX);
	}
	marks_consistency_check(mt);
	mt_validate(mt);

	index = 0;
	for (i = 0; i < 8192; i++) {
		/* 4099 is just a large prime for striding */
		index = (index + 4099) & MARKS_STRESS_LAST;
		last = min(index + i % 97, (unsigned long)MARKS_STRESS_LAST);

		switch (i % 4) {
		case 0:
			mtree_store_range(mt, index, last, xa_mk_value(i),
					  GFP_KERNEL);
			break;
		case 1:
			mtree_store_range(mt, index, last, NULL, GFP_KERNEL);
			break;
		case 2:
			if (mtree_load(mt, index))
				mtree_set_mark(mt, index, i & MT_MARK_MAX);
			break;
		case 3:
			if (mtree_load(mt, index))
				mtree_clear_mark(mt, index, i & MT_MARK_MAX);
			break;
		}

		if (!(i % 256)) {
			marks_consistency_check(mt);
			mt_validate(mt);
		}
	}

	/* Overwrite portions and ensure the marks propagate up */
	for (i = 0; i < 16; i++) {
		index = i * 1024 + 100;
		last = index + 800;
		if (i & 1) {
			mtree_store_range(mt, index, last, NULL, GFP_KERNEL);
		} else {
			mtree_store_range(mt, index, last, xa_mk_value(i),
					  GFP_KERNEL);
			mtree_set_mark(mt, index, i & MT_MARK_MAX);
		}
		marks_consistency_check(mt);
		mt_validate(mt);
	}
}

/* Verify mark inheritance, overwrite preservation, and NULL clearing. */
static noinline void __init marks_store_testing(struct maple_tree *mt)
{
	unsigned long i, n;

	mtree_store(mt, 5, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));
	mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));

	mtree_store(mt, 0, xa_mk_value(0), GFP_KERNEL);
	mtree_set_mark(mt, 0, 2);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 0, 2));
	mt_validate(mt);
	mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_empty(mt));

	for (i = 0; i < 10; i++)
		mtree_store(mt, i, xa_mk_value(i), GFP_KERNEL);
	mtree_set_mark(mt, 5, 1);
	mtree_set_mark(mt, 5, 6);
	mt_validate(mt);
	mtree_store(mt, 5, xa_mk_value(50), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 5, 1));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 5, 6));
	mt_validate(mt);
	mtree_store(mt, 5, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, mt_marked(mt, 1));
	MT_BUG_ON(mt, mt_marked(mt, 6));
	mt_validate(mt);
	mtree_store(mt, 5, xa_mk_value(5), GFP_KERNEL);
	MT_BUG_ON(mt, mtree_get_mark(mt, 5, 1));
	MT_BUG_ON(mt, mtree_get_mark(mt, 5, 6));
	mt_validate(mt);
	mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_KERNEL);

	mtree_store_range(mt, 0, 9, xa_mk_value(0), GFP_KERNEL);
	mtree_store_range(mt, 10, 19, xa_mk_value(1), GFP_KERNEL);
	mtree_store_range(mt, 20, 29, xa_mk_value(2), GFP_KERNEL);
	mtree_set_mark(mt, 10, 3);
	mt_validate(mt);
	mtree_store_range(mt, 13, 16, xa_mk_value(9), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 10, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 12, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 13, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 16, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 17, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 19, 3));
	mt_validate(mt);
	mtree_store_range(mt, 22, 27, xa_mk_value(3), GFP_KERNEL);
	mtree_store_range(mt, 25, 29, xa_mk_value(4), GFP_KERNEL);
	MT_BUG_ON(mt, mtree_get_mark(mt, 25, 3));
	mtree_store_range(mt, 19, 23, xa_mk_value(5), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 19, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 23, 3));
	MT_BUG_ON(mt, mtree_get_mark(mt, 24, 3));
	mt_validate(mt);
	mtree_set_mark(mt, 0, 4);
	mtree_store_range(mt, 8, 11, xa_mk_value(8), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 7, 4));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 8, 4));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 8, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 11, 4));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 11, 3));
	MT_BUG_ON(mt, mtree_get_mark(mt, 12, 4));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 12, 3));
	mt_validate(mt);
	mtree_store_range(mt, 17, 18, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, mtree_get_mark(mt, 17, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 19, 3));
	mt_validate(mt);
	mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_KERNEL);

	n = MAPLE_MRANGE64_SLOTS - 3;
	for (i = 0; i < n; i++)
		mtree_store(mt, i, xa_mk_value(i), GFP_KERNEL);
	mtree_store_range(mt, n, n + 100, xa_mk_value(n), GFP_KERNEL);
	mtree_store(mt, n + 101, xa_mk_value(n + 101), GFP_KERNEL);
	mtree_set_mark(mt, n, 7);
	mtree_set_mark(mt, n + 101, 0);
	mt_validate(mt);
	mtree_store(mt, n + 50, xa_mk_value(n + 50), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, n, 7));
	MT_BUG_ON(mt, !mtree_get_mark(mt, n + 49, 7));
	MT_BUG_ON(mt, !mtree_get_mark(mt, n + 50, 7));
	MT_BUG_ON(mt, !mtree_get_mark(mt, n + 51, 7));
	MT_BUG_ON(mt, !mtree_get_mark(mt, n + 100, 7));
	MT_BUG_ON(mt, !mtree_get_mark(mt, n + 101, 0));
	mt_validate(mt);
	mtree_store_range(mt, 0, ULONG_MAX, NULL, GFP_KERNEL);

	for (i = 0; i < 2000; i++)
		mtree_store(mt, i * 3, xa_mk_value(i), GFP_KERNEL);
	MT_BUG_ON(mt, mt_height(mt) < 3);
	mtree_set_mark(mt, 900, 5);
	MT_BUG_ON(mt, !mt_marked(mt, 5));
	mt_validate(mt);
	mtree_clear_mark(mt, 900, 5);
	MT_BUG_ON(mt, mt_marked(mt, 5));
	mt_validate(mt);

	mtree_set_mark(mt, 903, 5);
	mt_validate(mt);
	mtree_erase(mt, 903);
	MT_BUG_ON(mt, mt_marked(mt, 5));
	mt_validate(mt);

	mtree_set_mark(mt, 300, 5);
	mtree_set_mark(mt, 4500, 5);
	mt_validate(mt);
	mtree_erase(mt, 300);
	MT_BUG_ON(mt, !mt_marked(mt, 5));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 4500, 5));
	mt_validate(mt);

	mtree_set_mark(mt, 1500, 6);
	for (i = 1200; i < 1800; i += 3) {
		if (i == 1500)
			continue;
		mtree_erase(mt, i);
		if (!(i % 30))
			mt_validate(mt);
	}
	MT_BUG_ON(mt, !mtree_get_mark(mt, 1500, 6));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 4500, 5));
	mt_validate(mt);

	mtree_store_range(mt, 1000, 2000, NULL, GFP_KERNEL);
	MT_BUG_ON(mt, mt_marked(mt, 6));
	MT_BUG_ON(mt, !mt_marked(mt, 5));
	mt_validate(mt);

	mtree_set_mark(mt, 3000, 2);
	mtree_set_mark(mt, 3600, 2);
	mtree_store_range(mt, 3001, 3599, xa_mk_value(1), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 3000, 2));
	MT_BUG_ON(mt, mtree_get_mark(mt, 3001, 2));
	MT_BUG_ON(mt, mtree_get_mark(mt, 3599, 2));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 3600, 2));
	mt_validate(mt);

	mtree_set_mark(mt, 4002, 1);
	mtree_set_mark(mt, 4503, 3);
	mtree_set_mark(mt, 4998, 4);
	MT_BUG_ON(mt, mtree_get_mark(mt, 4500, 1));
	mtree_store_range(mt, 4000, 5000, xa_mk_value(2), GFP_KERNEL);
	MT_BUG_ON(mt, !mtree_get_mark(mt, 4000, 1));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 4000, 3));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 4000, 4));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 5000, 5));
	MT_BUG_ON(mt, mtree_get_mark(mt, 4000, 2));
	MT_BUG_ON(mt, mt_marked(mt, 6));
	mt_validate(mt);
}

static noinline void __init marks_dup_testing(void)
{
	struct maple_tree src, dst;
	int i, ret;
	void *entry;
	MA_STATE(mas, &src, 0, 0);

	mt_init_flags(&src, MT_FLAGS_MARKS);
	for (i = 0; i < 600; i++) {
		unsigned long index = i * 7;
		uint8_t mark = i & MT_MARK_MAX;

		mtree_store_range(&src, index, index + 3, xa_mk_value(i), GFP_KERNEL);
		mtree_set_mark(&src, index, mark);
		if (i & BIT(2))
			mtree_set_mark(&src, index, (mark + 3) & MT_MARK_MAX);
		if (i & BIT(3))
			mtree_clear_mark(&src, index, mark);
	}

	mt_validate(&src);
	mt_init_flags(&dst, MT_FLAGS_MARKS);
	mt_set_non_kernel(UINT_MAX);
	ret = mtree_dup(&src, &dst, GFP_ATOMIC);
	mt_set_non_kernel(0);
	MT_BUG_ON(&src, ret != 0);

	rcu_read_lock();
	mas_for_each(&mas, entry, ULONG_MAX) {
		int mark;

		MT_BUG_ON(&src, mtree_load(&dst, mas.index) != entry);
		for (mark = 0; mark <= MT_MARK_MAX; mark++) {
			bool src_mark = mtree_get_mark(&src, mas.index, mark);
			bool dst_mark = mtree_get_mark(&dst, mas.index, mark);

			MT_BUG_ON(&src, src_mark != dst_mark);
		}
	}
	rcu_read_unlock();

	mtree_destroy(&dst);
	mtree_destroy(&src);
}

/* The marked search in both directions, with limits, over several leaves. */
static noinline void __init marks_rev_testing(struct maple_tree *mt)
{
	unsigned long i, n;
	void *entry;
	MA_STATE(mas, mt, 0, 0);

	for (i = 0; i < 2000; i++)
		MT_BUG_ON(mt, mtree_store_range(mt, i * 4, i * 4 + 1,
						xa_mk_value(i), GFP_KERNEL));
	for (i = 0; i < 2000; i += 10)
		mtree_set_mark(mt, i * 4, MT_MARK_3);

	mas_lock(&mas);
	mas_set(&mas, 0);
	n = 0;
	mas_for_each_marked(&mas, entry, ULONG_MAX, MT_MARK_3) {
		MT_BUG_ON(mt, mas.index != n * 40);
		MT_BUG_ON(mt, entry != xa_mk_value(n * 10));
		n++;
	}
	MT_BUG_ON(mt, n != 200);
	MT_BUG_ON(mt, mas.status != ma_overflow);

	mas_set(&mas, ULONG_MAX);
	n = 200;
	mas_for_each_marked_rev(&mas, entry, 0, MT_MARK_3) {
		n--;
		MT_BUG_ON(mt, mas.index != n * 40);
		MT_BUG_ON(mt, entry != xa_mk_value(n * 10));
	}
	MT_BUG_ON(mt, n != 0);
	MT_BUG_ON(mt, mas.status != ma_underflow);

	mas_set(&mas, 405);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 0, MT_MARK_3) != xa_mk_value(100));
	MT_BUG_ON(mt, mas.index != 400 || mas.last != 401);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 362, MT_MARK_3) != NULL);
	MT_BUG_ON(mt, mas.status != ma_underflow);
	mas_set(&mas, 405);
	MT_BUG_ON(mt, mas_find_marked(&mas, ULONG_MAX, MT_MARK_3) != xa_mk_value(110));
	MT_BUG_ON(mt, mas.index != 440 || mas.last != 441);
	MT_BUG_ON(mt, mas_find_marked(&mas, 479, MT_MARK_3) != NULL);
	MT_BUG_ON(mt, mas.status != ma_overflow);

	mas_set(&mas, 0);
	MT_BUG_ON(mt, mas_find_marked(&mas, ULONG_MAX, MT_MARK_5) != NULL);
	mas_set(&mas, ULONG_MAX);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 0, MT_MARK_5) != NULL);
	mas_unlock(&mas);

	mtree_clear_mark(mt, 400, MT_MARK_3);
	mas_lock(&mas);
	mas_set(&mas, 405);
	MT_BUG_ON(mt, mas_find_marked_rev(&mas, 0, MT_MARK_3) != xa_mk_value(90));
	MT_BUG_ON(mt, mas.index != 360);
	mas_set(&mas, 395);
	MT_BUG_ON(mt, mas_find_marked(&mas, ULONG_MAX, MT_MARK_3) != xa_mk_value(110));
	MT_BUG_ON(mt, mas.index != 440);
	mas_unlock(&mas);
	mt_validate(mt);
}

/* A tree without marks, or a mark above MT_MARK_MAX, refuses the mark. */
static noinline void __init check_mark_einval(struct maple_tree *mt)
{
	MA_STATE(mas, mt, 5, 5);

	mt_init_flags(mt, 0);
	MT_BUG_ON(mt, mtree_store(mt, 5, xa_mk_value(5), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_set_mark(mt, 5, MT_MARK_0) != -EINVAL);
	MT_BUG_ON(mt, mtree_clear_mark(mt, 5, MT_MARK_0) != -EINVAL);
	MT_BUG_ON(mt, mtree_get_mark(mt, 5, MT_MARK_0));
	mtree_lock(mt);
	mas_set_mark(&mas, MT_MARK_0);
	MT_BUG_ON(mt, !mas_is_err(&mas) || xa_err(mas.node) != -EINVAL);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, MT_FLAGS_MARKS);
	MT_BUG_ON(mt, mtree_store(mt, 5, xa_mk_value(5), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_set_mark(mt, 5, MT_MARK_MAX + 1) != -EINVAL);
	MT_BUG_ON(mt, mtree_set_mark(mt, 5, MT_MARK_0));
	MT_BUG_ON(mt, !mtree_get_mark(mt, 5, MT_MARK_0));
	MT_BUG_ON(mt, mtree_clear_mark(mt, 5, MT_MARK_0));
	MT_BUG_ON(mt, mtree_get_mark(mt, 5, MT_MARK_0));
	mtree_destroy(mt);
}

/* Single-leaf gap updates across root, range, and dense leaves. */
static noinline void __init check_leaf_gap_updates(struct maple_tree *mt,
						   unsigned int flags)
{
	unsigned long i;
	MA_STATE(mas, mt, 0, 0);

	mt_init_flags(mt, flags);
	MT_BUG_ON(mt, mtree_store_range(mt, 0, 10, xa_mk_value(1), GFP_KERNEL));
	mt_validate(mt);
	MT_BUG_ON(mt, mtree_store_range(mt, 11, ULONG_MAX, xa_mk_value(2),
					GFP_KERNEL));
	mt_validate(mt);
	mtree_lock(mt);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, ULONG_MAX, 1) != -EBUSY);
	mtree_unlock(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 4, 7, NULL, GFP_KERNEL));
	mt_validate(mt);
	mtree_lock(mt);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 100, 4));
	MT_BUG_ON(mt, mas.index != 4);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	for (i = 0; i < 40; i++)
		MT_BUG_ON(mt, mtree_store_range(mt, i * 20, i * 20 + 9,
						xa_mk_value(i + 1), GFP_KERNEL));
	MT_BUG_ON(mt, mtree_store_range(mt, 20, 29, NULL, GFP_KERNEL));
	mt_validate(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 70, 79, xa_mk_value(70), GFP_KERNEL));
	mt_validate(mt);
	MT_BUG_ON(mt, mtree_store_range(mt, 70, 79, NULL, GFP_KERNEL));
	mt_validate(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 80, 94, xa_mk_value(80), GFP_KERNEL));
	mt_validate(mt);
	mtree_lock(mt);
	mas_set_range(&mas, 90, 94);
	mt_set_non_kernel(UINT_MAX);
	MT_BUG_ON(mt, mas_preallocate(&mas, NULL, GFP_ATOMIC));
	mt_set_non_kernel(0);
	mas_store_prealloc(&mas, NULL);
	mtree_unlock(mt);
	mt_validate(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 84, 85, NULL, GFP_KERNEL));
	mt_validate(mt);
	MT_BUG_ON(mt, mtree_store_range(mt, 80, 89, xa_mk_value(80), GFP_KERNEL));
	mt_validate(mt);

	mtree_lock(mt);
	mas_set_range(&mas, 40, 49);
	mt_set_non_kernel(UINT_MAX);
	MT_BUG_ON(mt, mas_preallocate(&mas, NULL, GFP_ATOMIC));
	mt_set_non_kernel(0);
	mas_store_prealloc(&mas, NULL);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 120, 50));
	MT_BUG_ON(mt, mas.index != 10);
	mtree_unlock(mt);
	mt_validate(mt);

	MT_BUG_ON(mt, mtree_store_range(mt, 25, 39, xa_mk_value(25), GFP_KERNEL));
	mt_validate(mt);
	mtree_lock(mt);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 120, 21) != -EBUSY);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 120, 20));
	MT_BUG_ON(mt, mas.index != 40);
	mtree_unlock(mt);
	mtree_destroy(mt);

	mt_init_flags(mt, flags);
	for (i = 0; i < 200; i++)
		MT_BUG_ON(mt, mtree_store(mt, i, xa_mk_value(i + 1), GFP_KERNEL));
	for (i = 5; i <= 9; i++) {
		MT_BUG_ON(mt, mtree_store(mt, i, NULL, GFP_KERNEL));
		mt_validate(mt);
	}
	mtree_lock(mt);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 25, 5));
	MT_BUG_ON(mt, mas.index != 5);
	mtree_unlock(mt);

	MT_BUG_ON(mt, mtree_store(mt, 7, xa_mk_value(8), GFP_KERNEL));
	mt_validate(mt);
	mtree_lock(mt);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 25, 3) != -EBUSY);
	mas_reset(&mas);
	MT_BUG_ON(mt, mas_empty_area(&mas, 0, 25, 2));
	MT_BUG_ON(mt, mas.index != 5);
	mtree_unlock(mt);
	mtree_destroy(mt);
}

static DEFINE_MTREE(tree);
static int __init maple_tree_seed(void)
{
	unsigned long set[] = { 5015, 5014, 5017, 25, 1000,
				1001, 1002, 1003, 1005, 0,
				5003, 5002};
	void *ptr = &set;

	pr_info("\nTEST STARTING\n\n");

#if defined(BENCH_SLOT_STORE)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_slot_store(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_NODE_STORE)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_node_store(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_AWALK)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_awalk(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_AWALK_VMA)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_awalk_vma(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_WALK)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_walk(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_LOAD)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_load(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_FORK)
#define BENCH
	bench_forking();
	goto skip;
#endif
#if defined(BENCH_MT_FOR_EACH)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_mt_for_each(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_MAS_FOR_EACH)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_mas_for_each(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_MAS_PREV)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_mas_prev(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_MAS_FIND_MARKED)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_MARKS | MT_FLAGS_USE_RCU);
	bench_mas_find_marked(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_CYCLIC)
#define BENCH
	mt_init_flags(&tree, 0);
	bench_cyclic(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
#if defined(BENCH_CYCLIC_ALLOC)
#define BENCH
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	bench_cyclic(&tree);
	mtree_destroy(&tree);
	goto skip;
#endif
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_deficient_node(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_store_null(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_root_expand(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_iteration(&tree);
	mtree_destroy(&tree);

	check_forking();

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_mas_store_gfp(&tree);
	mtree_destroy(&tree);

	/* Test ranges (store and insert) */
	mt_init_flags(&tree, 0);
	check_ranges(&tree);
	mtree_destroy(&tree);

#if defined(CONFIG_64BIT)
	/* These tests have ranges outside of 4GB */
	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_alloc_range(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_alloc_rev_range(&tree);
	mtree_destroy(&tree);
#endif

	mt_init_flags(&tree, 0);

	check_load(&tree, set[0], NULL);       /* See if 5015 -> NULL */

	check_insert(&tree, set[9], &tree);     /* Insert 0 */
	check_load(&tree, set[9], &tree);       /* See if 0 -> &tree */
	check_load(&tree, set[0], NULL);       /* See if 5015 -> NULL */

	check_insert(&tree, set[10], ptr);      /* Insert 5003 */
	check_load(&tree, set[9], &tree);       /* See if 0 -> &tree */
	check_load(&tree, set[11], NULL);       /* See if 5002 -> NULL */
	check_load(&tree, set[10], ptr);       /* See if 5003 -> ptr */

	/* Clear out the tree */
	mtree_destroy(&tree);

	/* Try to insert, insert a dup, and load back what was inserted. */
	mt_init_flags(&tree, 0);
	check_insert(&tree, set[0], &tree);     /* Insert 5015 */
	check_dup_insert(&tree, set[0], &tree); /* Insert 5015 again */
	check_load(&tree, set[0], &tree);       /* See if 5015 -> &tree */

	/*
	 * Second set of tests try to load a value that doesn't exist, inserts
	 * a second value, then loads the value again
	 */
	check_load(&tree, set[1], NULL);        /* See if 5014 -> NULL */
	check_insert(&tree, set[1], ptr);       /* insert 5014 -> ptr */
	check_load(&tree, set[1], ptr);         /* See if 5014 -> ptr */
	check_load(&tree, set[0], &tree);       /* See if 5015 -> &tree */
	/*
	 * Tree currently contains:
	 * p[0]: 14 -> (nil) p[1]: 15 -> ptr p[2]: 16 -> &tree p[3]: 0 -> (nil)
	 */
	check_insert(&tree, set[6], ptr);       /* insert 1002 -> ptr */
	check_insert(&tree, set[7], &tree);       /* insert 1003 -> &tree */

	check_load(&tree, set[0], &tree);       /* See if 5015 -> &tree */
	check_load(&tree, set[1], ptr);         /* See if 5014 -> ptr */
	check_load(&tree, set[6], ptr);         /* See if 1002 -> ptr */
	check_load(&tree, set[7], &tree);       /* 1003 = &tree ? */

	/* Clear out tree */
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	/* Test inserting into a NULL hole. */
	check_insert(&tree, set[5], ptr);       /* insert 1001 -> ptr */
	check_insert(&tree, set[7], &tree);       /* insert 1003 -> &tree */
	check_insert(&tree, set[6], ptr);       /* insert 1002 -> ptr */
	check_load(&tree, set[5], ptr);         /* See if 1001 -> ptr */
	check_load(&tree, set[6], ptr);         /* See if 1002 -> ptr */
	check_load(&tree, set[7], &tree);       /* See if 1003 -> &tree */

	/* Clear out the tree */
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	/*
	 *       set[] = {5015, 5014, 5017, 25, 1000,
	 *                1001, 1002, 1003, 1005, 0,
	 *                5003, 5002};
	 */

	check_insert(&tree, set[0], ptr); /* 5015 */
	check_insert(&tree, set[1], &tree); /* 5014 */
	check_insert(&tree, set[2], ptr); /* 5017 */
	check_insert(&tree, set[3], &tree); /* 25 */
	check_load(&tree, set[0], ptr);
	check_load(&tree, set[1], &tree);
	check_load(&tree, set[2], ptr);
	check_load(&tree, set[3], &tree);
	check_insert(&tree, set[4], ptr); /* 1000 < Should split. */
	check_load(&tree, set[0], ptr);
	check_load(&tree, set[1], &tree);
	check_load(&tree, set[2], ptr);
	check_load(&tree, set[3], &tree); /*25 */
	check_load(&tree, set[4], ptr);
	check_insert(&tree, set[5], &tree); /* 1001 */
	check_load(&tree, set[0], ptr);
	check_load(&tree, set[1], &tree);
	check_load(&tree, set[2], ptr);
	check_load(&tree, set[3], &tree);
	check_load(&tree, set[4], ptr);
	check_load(&tree, set[5], &tree);
	check_insert(&tree, set[6], ptr);
	check_load(&tree, set[0], ptr);
	check_load(&tree, set[1], &tree);
	check_load(&tree, set[2], ptr);
	check_load(&tree, set[3], &tree);
	check_load(&tree, set[4], ptr);
	check_load(&tree, set[5], &tree);
	check_load(&tree, set[6], ptr);
	check_insert(&tree, set[7], &tree);
	check_load(&tree, set[0], ptr);
	check_insert(&tree, set[8], ptr);

	check_insert(&tree, set[9], &tree);

	check_load(&tree, set[0], ptr);
	check_load(&tree, set[1], &tree);
	check_load(&tree, set[2], ptr);
	check_load(&tree, set[3], &tree);
	check_load(&tree, set[4], ptr);
	check_load(&tree, set[5], &tree);
	check_load(&tree, set[6], ptr);
	check_load(&tree, set[9], &tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	check_seq(&tree, 16, false);
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	check_seq(&tree, 1000, true);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_rev_seq(&tree, 1000, true);
	mtree_destroy(&tree);

	check_lower_bound_split(&tree);
	check_upper_bound_split(&tree);
	check_mid_split(&tree);

	mt_init_flags(&tree, 0);
	check_next_entry(&tree);
	check_find(&tree);
	check_find_2(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_prev_entry(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_node_overwrite(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	next_prev_test(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_spanning_relatives(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_null_store_extend_boundaries(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_spanning_write_stress(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_rev_find(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	check_fuzzer(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_bnode_min_spanning(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_empty_area_window(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_empty_area_fill(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_state_handling(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	alloc_cyclic_testing(&tree);
	mtree_destroy(&tree);

	check_restart_no_node(&tree);

	mt_init_flags(&tree, 0);
	alloc_cyclic_testing(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_MARKS);
	alloc_cyclic_testing(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_empty_area_resume(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	check_empty_area_resume(&tree);
	mtree_destroy(&tree);

	check_store_root_status(&tree);

	check_empty_area_rev_resume(&tree, MT_FLAGS_ALLOC_RANGE);
	check_rev_root_empty(&tree);
	check_setup_and_marked_resume(&tree);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_rev_gap_first(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	check_rev_gap_first(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, 0);
	check_plain_gaps(&tree);
	mtree_destroy(&tree);

	check_empty_area_rev_resume(&tree, 0);

	mt_init_flags(&tree, MT_FLAGS_ALLOC_RANGE);
	check_u64_api(&tree);
	mtree_destroy(&tree);

	check_range64_in_rcu(&tree);

	check_leaf_gap_updates(&tree, MT_FLAGS_ALLOC_RANGE);
	check_leaf_gap_updates(&tree, MT_FLAGS_ALLOC_RANGE | MT_FLAGS_USE_RCU);

	mt_init_flags(&tree, MT_FLAGS_MARKS);
	marks_store_testing(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_MARKS | MT_FLAGS_USE_RCU);
	marks_store_testing(&tree);
	mtree_destroy(&tree);

	marks_dup_testing();

	mt_init_flags(&tree, MT_FLAGS_MARKS | MT_FLAGS_USE_RCU);
	marks_stress_testing(&tree);
	mtree_destroy(&tree);

	mt_init_flags(&tree, MT_FLAGS_MARKS);
	marks_rev_testing(&tree);
	mtree_destroy(&tree);

	check_mark_einval(&tree);

#if defined(BENCH)
skip:
#endif
	rcu_barrier();
	pr_info("maple_tree: %u of %u tests passed\n",
			atomic_read(&maple_tree_tests_passed),
			atomic_read(&maple_tree_tests_run));
	if (atomic_read(&maple_tree_tests_run) ==
	    atomic_read(&maple_tree_tests_passed))
		return 0;

	return -EINVAL;
}

static void __exit maple_tree_harvest(void)
{

}

module_init(maple_tree_seed);
module_exit(maple_tree_harvest);
MODULE_AUTHOR("Liam R. Howlett <liam@infradead.org>");
MODULE_DESCRIPTION("maple tree API test module");
MODULE_LICENSE("GPL");
