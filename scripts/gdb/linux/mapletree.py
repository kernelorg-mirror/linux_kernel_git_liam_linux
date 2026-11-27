# SPDX-License-Identifier: GPL-2.0
#
#  Maple tree helpers
#
# Copyright (c) 2025 Broadcom
#
# Authors:
#  Florian Fainelli <florian.fainelli@broadcom.com>

import gdb

from linux import utils
from linux import constants
from linux import xarray

maple_tree_root_type = utils.CachedType("struct maple_tree")
maple_node_type = utils.CachedType("struct maple_node")
maple_enode_type = utils.CachedType("void")

maple_invalid = 0
maple_leaf_64 = 1
maple_leaf_32 = 2
maple_dense = 3
maple_range_64 = 4
maple_range_32 = 5
maple_copy = 6
maple_arange_64 = maple_range_64 | constants.LX_MAPLE_TYPE_ALLOC
maple_arange_32 = maple_range_32 | constants.LX_MAPLE_TYPE_ALLOC
maple_mleaf_64 = maple_leaf_64 | constants.LX_MAPLE_TYPE_MARKS
maple_mleaf_32 = maple_leaf_32 | constants.LX_MAPLE_TYPE_MARKS
maple_mdense = maple_dense | constants.LX_MAPLE_TYPE_MARKS
maple_mrange_64 = maple_range_64 | constants.LX_MAPLE_TYPE_MARKS
maple_mrange_32 = maple_range_32 | constants.LX_MAPLE_TYPE_MARKS

mt_tree_bits = {
    maple_leaf_64: constants.LX_MAPLE_TYPE_MARKS,
    maple_leaf_32: constants.LX_MAPLE_TYPE_MARKS,
    maple_dense: constants.LX_MAPLE_TYPE_MARKS,
    maple_range_64: constants.LX_MAPLE_TYPE_ALLOC | constants.LX_MAPLE_TYPE_MARKS,
    maple_range_32: constants.LX_MAPLE_TYPE_ALLOC | constants.LX_MAPLE_TYPE_MARKS,
}

U64_MAX = (1 << 64) - 1
U32_MAX = (1 << 32) - 1

class Mas(object):
    ma_active = 0
    ma_start = 1
    ma_root = 2
    ma_none = 3
    ma_pause = 4
    ma_overflow = 5
    ma_underflow = 6
    ma_error = 7

    def __init__(self, mt, first, end):
        if mt.type == maple_tree_root_type.get_type().pointer():
            self.tree = mt.dereference()
        elif mt.type == maple_tree_root_type.get_type():
            self.tree = mt
        else:
            raise gdb.GdbError("must be {} not {}"
                               .format(maple_tree_root_type.get_type().pointer(), mt.type))
        self.index = int(first)
        self.last = int(end)
        self.node = None
        self.status = self.ma_start
        self.min = 0
        self.max = U64_MAX
        self.root_64b = True

    def is_start(self):
        # mas_is_start()
        return self.status == self.ma_start

    def is_ptr(self):
        # mas_is_ptr()
        return self.status == self.ma_root

    def is_none(self):
        # mas_is_none()
        return self.status == self.ma_none

    def root(self):
        # mas_root()
        return self.tree['ma_root'].cast(maple_enode_type.get_type().pointer())

    def start(self):
        # mas_start()
        if self.is_start() is False:
            return None

        self.min = 0
        self.max = U64_MAX
        self.root_64b = True

        while True:
            self.depth = 0
            root = self.root()
            if xarray.xa_is_node(root):
                self.depth = 0
                self.status = self.ma_active
                self.node = mte_safe_root(root)
                self.offset = 0
                if mte_dead_node(self.node) is True:
                    continue

                self.root_64b = not node_is_32b(mte_base_type(self.node))
                self.max = U64_MAX if self.root_64b else U32_MAX
                return None

            self.node = None
            # Empty tree
            if root == 0:
                self.status = self.ma_none
                self.offset = constants.LX_MAPLE_NODE_SLOTS
                return None

            # Single entry tree
            self.status = self.ma_root
            self.offset = constants.LX_MAPLE_NODE_SLOTS

            if self.index != 0:
                return None

            return root

        return None

    def reset(self):
        # mas_reset()
        self.status = self.ma_start
        self.node = None

def mte_safe_root(node):
    if node.type != maple_enode_type.get_type().pointer():
        raise gdb.GdbError("{} must be {} not {}"
                           .format(mte_safe_root.__name__, maple_enode_type.get_type().pointer(), node.type))
    ulong_type = utils.get_ulong_type()
    indirect_ptr = node.cast(ulong_type) & ~0x2
    val = indirect_ptr.cast(maple_enode_type.get_type().pointer())
    return val

def mt_tree_type(mt):
    flags = int(mt['ma_flags'])
    return (flags >> constants.LX_MT_FLAGS_TYPE_SHIFT) & (
        constants.LX_MAPLE_TYPE_ALLOC | constants.LX_MAPLE_TYPE_MARKS)

def mte_base_type(entry):
    ulong_type = utils.get_ulong_type()
    if entry.type == maple_enode_type.get_type().pointer():
        val = entry.cast(ulong_type)
    elif entry.type == ulong_type:
        val = entry
    else:
        raise gdb.GdbError("{} must be {} not {}"
                           .format(mte_base_type.__name__, maple_enode_type.get_type().pointer(), entry.type))
    return (int(val) >> constants.LX_MAPLE_NODE_TYPE_SHIFT) & constants.LX_MAPLE_NODE_TYPE_MASK

def mt_node_type(mt, entry):
    base = mte_base_type(entry)
    return base | (mt_tree_type(mt) & mt_tree_bits.get(base, 0))

def ma_dead_node(node):
    if node.type != maple_node_type.get_type().pointer():
        raise gdb.GdbError("{} must be {} not {}"
                           .format(ma_dead_node.__name__, maple_node_type.get_type().pointer(), node.type))
    ulong_type = utils.get_ulong_type()
    indirect_ptr = node['parent'].cast(ulong_type) & ~constants.LX_MAPLE_NODE_MASK
    return indirect_ptr == node.cast(ulong_type)

def mte_to_node(enode):
    ulong_type = utils.get_ulong_type()
    if enode.type == maple_enode_type.get_type().pointer():
        indirect_ptr = enode.cast(ulong_type)
    elif enode.type == ulong_type:
        indirect_ptr = enode
    else:
        raise gdb.GdbError("{} must be {} not {}"
                           .format(mte_to_node.__name__, maple_enode_type.get_type().pointer(), enode.type))
    indirect_ptr = indirect_ptr & ~constants.LX_MAPLE_NODE_MASK
    return indirect_ptr.cast(maple_node_type.get_type().pointer())

def mte_dead_node(enode):
    if enode.type != maple_enode_type.get_type().pointer():
        raise gdb.GdbError("{} must be {} not {}"
                           .format(mte_dead_node.__name__, maple_enode_type.get_type().pointer(), enode.type))
    node = mte_to_node(enode)
    return ma_dead_node(node)

def ma_is_leaf(tp):
    return (tp & constants.LX_MAPLE_NODE_TYPE_MASK) < maple_range_64

def ma_is_dense(tp):
    return tp in (maple_dense, maple_mdense)

def node_is_32b(tp):
    return (tp & constants.LX_MAPLE_NODE_TYPE_MASK) in (maple_leaf_32, maple_range_32)

def mt_pivots(t):
    if ma_is_dense(t):
        return 0
    elif t in (maple_leaf_64, maple_range_64):
        return constants.LX_MAPLE_RANGE64_SLOTS - 1
    elif t == maple_arange_64:
        return constants.LX_MAPLE_ARANGE64_SLOTS - 1
    elif t in (maple_mleaf_64, maple_mrange_64):
        return constants.LX_MAPLE_MRANGE64_SLOTS - 1
    elif t in (maple_leaf_32, maple_range_32):
        return constants.LX_MAPLE_RANGE32_SLOTS - 1
    elif t == maple_arange_32:
        return constants.LX_MAPLE_ARANGE32_SLOTS - 1
    elif t in (maple_mleaf_32, maple_mrange_32):
        return constants.LX_MAPLE_MRANGE32_SLOTS - 1

def ma_pivots(node, t):
    if node.type != maple_node_type.get_type().pointer():
        raise gdb.GdbError("{}: must be {} not {}"
                           .format(ma_pivots.__name__, maple_node_type.get_type().pointer(), node.type))
    if t == maple_arange_64:
        return node['ma64']['pivot']
    elif t in (maple_leaf_64, maple_range_64):
        return node['mr64']['pivot']
    elif t in (maple_mleaf_64, maple_mrange_64):
        return node['mm64']['pivot']
    elif t == maple_arange_32:
        return node['ma32']['pivot']
    elif t in (maple_leaf_32, maple_range_32):
        return node['mr32']['pivot']
    elif t in (maple_mleaf_32, maple_mrange_32):
        return node['mm32']['pivot']
    else:
        return None

def ma_slots(node, tp):
    if node.type != maple_node_type.get_type().pointer():
        raise gdb.GdbError("{}: must be {} not {}"
                           .format(ma_slots.__name__, maple_node_type.get_type().pointer(), node.type))
    if tp == maple_arange_64:
        return node['ma64']['slot']
    elif tp in (maple_range_64, maple_leaf_64):
        return node['mr64']['slot']
    elif tp in (maple_mrange_64, maple_mleaf_64):
        return node['mm64']['slot']
    elif tp == maple_arange_32:
        return node['ma32']['slot']
    elif tp in (maple_range_32, maple_leaf_32):
        return node['mr32']['slot']
    elif tp in (maple_mrange_32, maple_mleaf_32):
        return node['mm32']['slot']
    elif tp == maple_dense:
        return node['dense']['slot']
    elif tp == maple_mdense:
        return node['mdense']['slot']
    else:
        return None

def mt_slot(mt, slots, offset):
    ulong_type = utils.get_ulong_type()
    return slots[offset].cast(ulong_type)

def mtree_lookup_walk(mas):
    n = mas.node
    cur_min = mas.min

    while True:
        node = mte_to_node(n)
        tp = mt_node_type(mas.tree, n)
        slots = ma_slots(node, tp)
        rel = mas.index - cur_min

        if ma_is_dense(tp):
            n = mt_slot(mas.tree, slots, rel)
            if ma_dead_node(node) is True:
                mas.reset()
                return None
            break

        pivots = ma_pivots(node, tp)
        end = mt_pivots(tp)
        offset = 0
        while offset < end:
            if int(pivots[offset]) >= rel:
                break
            offset += 1

        if offset:
            cur_min += int(pivots[offset - 1]) + 1

        n = mt_slot(mas.tree, slots, offset)
        if ma_dead_node(node) is True:
            mas.reset()
            return None

        if ma_is_leaf(tp) is True:
            break

    return n

def mtree_load(mt, index):
    # MT_STATE(...)
    mas = Mas(mt, index, index)
    entry = None

    while True:
        entry = mas.start()
        if mas.is_none():
            return None

        if mas.is_ptr():
            if index != 0:
                entry = None
            return entry

        if mas.index > mas.max:
            return None

        entry = mtree_lookup_walk(mas)
        if entry is None and mas.is_start():
            continue
        else:
            break

    if xarray.xa_is_zero(entry):
        return None

    return entry
