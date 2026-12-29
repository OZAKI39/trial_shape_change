"""从一条运行里按步取样本：一步旋钮 = 一条样本（旋钮 + 之前的泡泡团 → 之后的泡泡团）。

之前的泡泡团（交给模型的）：这一步开始那张画面里面积最大的 clumps_in 个（4 个），其余算背景。
之后的泡泡团（模型要答的）：这一步结束那张画面里，由这 4 个变来的泡泡团，最多 slots_out 个（8 个），面积大的在前。

"由谁变来"按泡的去向定：仿真里知道每个粒子（一组泡）在每张画面里落在哪个泡泡团的轮廓里（camera.owners），
之后的某个团里只要有泡原来在之前的某个团里，就算由它变来。不用跟踪程序记的合并、分裂事件，因为两个团在一帧
（20.4 毫秒）之内并到一起时，跟踪程序认不出这是合并，只会记成"丢了一个"。泡泡团的位置、形状仍然是跟踪程序量的。

每个泡泡团的数（NUMBERS，都换成了设备上的单位）：
    along_um, across_um   位置，从 helmet 的对准点量起：沿竖通道、横跨通道（微米）
    area_um2              面积
    length_um, width_um   长、宽（跟踪程序的 major、minor）
    angle_deg             长轴方向（0–180°，0 = 沿竖通道；跟踪程序在画面里的量法）
    waist, solidity       腰、实心度
之前的泡泡团另有上一步挪了多少（move_along_um, move_across_um）；第一步没有上一步，记 0，has_history 为假。
只存不喂的数（EXTRAS）：圆度、等效直径、弯、是否碰到画面边；以及每步"4 个之外的暗区面积"。
有设计步的运行另有两样只存不喂的标记（aimed_at；generate.py 写进样本文件）：target_slot 这一步的声阱对准的是交给模型的第几个团
（随机步、对准的团不在这几个里是 −1），target_seen 对准的团的泡一步以后还有几成看得见。
粒子走到有壁那一段的尽头会离场（2026-12-14 起；离场以后它的位置是空值，不属于任何一个团）。泡离了场的团照旧记：部分离场是
unseen_fraction 里的一部分，全部离场就是 lost。另有三样只存不喂的标记（gone；generate.py 写进样本文件），验收时用来把“团找不到”
按原因分开：left_fraction 每个团的泡在这一步里有几成从尽头离了场，outside_fraction 有几成还在场、但一步结束时在画面外面，
left_bubbles 这一步里一共有多少个泡离场。

每条样本另外记下的事情：
    after_from       之后的每个团里，来自 4 个之中每一个的泡占这个团的几成（slots_out × clumps_in）
    lost             4 个之中，哪个到这一步结束时已经找不到由它变来的团（走出画面，或碎到跟踪程序认不出）
    unseen_fraction  4 个之中每一个的泡，到这一步结束时有几成不在任何一个认出来的团里
    split            4 个之中有一个变成了不止一个团
    merge            之后的某个团里有来自 4 个之中不止一个的泡
    merge_with_other 之后的某个团里还有来自 4 个之外的团的泡

另一种取法（around_main）："主要的团 + 近邻"。每一步里面积最大的几个团各当一次主要的团，各出一条样本：
交给模型的是主要的团和离它最近的几个团（不论大小），要答的只是主要的团变成了什么。数的含义同上。
"""

import numpy as np

NUMBERS = ("along_um", "across_um", "area_um2", "length_um", "width_um", "angle_deg", "waist", "solidity")
EXTRAS = ("circularity", "eq_diam_um", "bend_um", "at_edge")


def device_units(objects, view_centre_y_m, camera, view_at_m=None):
    """跟踪程序的表（像素）→ 设备上的单位，位置从对准点量起。返回 {列名: 数组}，行与 objects 相同。
    view_at_m：每张画面拍的时候画面从原来的地方挪开了多少（画面数 × 3，米；画面跟着团走时 generate.view_of_frames 给的），
    位置加上它才是固定坐标里的；不给 = 画面没有挪过。"""
    um = camera["um_per_px"]
    rows, cols = camera["shape_px"]
    moved_um = np.zeros((len(objects["frame"]), 3)) if view_at_m is None else view_at_m[objects["frame"]] * 1e6
    return dict(
        frame=objects["frame"], id=objects["id"],
        along_um=(objects["cx"] + 0.5 - cols / 2) * um + view_centre_y_m * 1e6 + moved_um[:, 1],
        across_um=(objects["cy"] + 0.5 - rows / 2) * um + moved_um[:, 0],
        area_um2=objects["area"] * um**2, length_um=objects["major"] * um, width_um=objects["minor"] * um,
        angle_deg=objects["angle"], waist=objects["waist"], solidity=objects["solidity"],
        circularity=objects["circularity"], eq_diam_um=objects["eq_diam"] * um, bend_um=objects["bend_px"] * um,
        at_edge=objects["at_edge"].astype(float),
    )


def carried(owner_before, owner_after, bubbles):
    """{之后的编号: {之前的编号: 带过来几个泡}}。owner_*：每个粒子在那张画面里属于哪个团（0 = 不属于任何一个）。"""
    out = {}
    for later, earlier, count in zip(owner_after, owner_before, bubbles):
        if later > 0 and earlier > 0:
            row = out.setdefault(int(later), {})
            row[int(earlier)] = row.get(int(earlier), 0) + int(count)
    return out


def aimed_at(owner_before, owner_after, ids, target, bubbles):
    """设计步对准的那个团，在样本里是谁、一步以后还看不看得见（只存不喂的标记；随机步 target 全是 False）。

    owner_before、owner_after：这一步开始、结束那张画面里每个粒子属于哪个团（0 = 不属于任何一个）；ids：交给模型的各个团的编号
    （没有团的格子是 0）；target：对准的那个团的粒子（bool）；bubbles：每个粒子代表几个泡。
    返回 (第几个, 看得见的份额)：对准的团的泡落在交给模型的哪个团里最多，就是第几个，一个也不在它们里面时是 −1；
    看得见的份额 = 对准的团的泡到这一步结束时有几成在认出来的团里（走出画面、碎到认不出的不算；随机步记 0）。
    """
    held = np.array([bubbles[target & (owner_before == i)].sum() if i > 0 else 0 for i in ids])
    seen = bubbles[target & (owner_after > 0)].sum() / max(bubbles[target].sum(), 1)
    return (int(held.argmax()) if held.any() else -1), float(seen)


def gone(owner_before, ids, bubbles, here_after, in_view_after):
    """交给模型的各个团的泡，到这一步结束时有几成从尽头离了场、几成还在场但在画面外面（只存不喂的标记）。

    owner_before：这一步开始那张画面里每个粒子属于哪个团；ids：各个团的编号（没有团的格子是 0）；bubbles：每个粒子代表几个泡；
    here_after、in_view_after：这一步结束时每个粒子还在不在场、在不在画面里（粒子，bool）。
    返回 (离场的份额, 在画面外的份额)：每个团一个数，没有团的格子是 0。
    """
    left, outside = np.zeros(len(ids), np.float32), np.zeros(len(ids), np.float32)
    for slot, ident in enumerate(ids):
        mine = (owner_before == ident) & (ident > 0)
        if mine.any():
            left[slot] = bubbles[mine & ~here_after].sum() / bubbles[mine].sum()
            outside[slot] = bubbles[mine & here_after & ~in_view_after].sum() / bubbles[mine].sum()
    return left, outside


def around_main(objects, owners, bubbles, view_centre_y_m, camera, steps, frames_per_step, mains, neighbours, slots_out, view_at_m=None):
    """一条运行的"主要的团 + 近邻"样本。返回 {数组名: 数组}，第一维是样本（一步里每个主要的团一条）。

    主要的团：这一步开始那张画面里面积最大的 mains 个，各当一次（clump 记它是第几大，从 0 数）。
    交给模型的团（1 + neighbours 个）：第 0 个是主要的团，后面是离它最近的 neighbours 个团，不论大小，从近到远；
        远近量边到边：中心距 − 两个团的等效半径（before_gap_um；主要的团自己记 0）。
    要答的团：这一步结束那张画面里由主要的团变来的团（里面有原来在主要的团里的泡），最多 slots_out 个，面积大的在前。
    after_from：要答的每个团里，来自交给模型的每一个团的泡占这个团的几成（slots_out × (1 + neighbours)）。
    lost、unseen_fraction 只说主要的团。split：主要的团变成了不止一个团；merge：要答的某个团里有来自近邻的泡；
    merge_with_other：要答的某个团里有来自没交给模型的团的泡。
    owners、bubbles、view_at_m 同 from_run。
    """
    table = device_units(objects, view_centre_y_m, camera, view_at_m)
    nodes = 1 + neighbours
    columns = dict(step=[], clump=[], before=[], before_mask=[], before_id=[], before_has_move=[], before_extra=[], before_gap_um=[],
                   after=[], after_mask=[], after_id=[], after_from=[], after_extra=[], lost=[], unseen_fraction=[], split=[], merge=[],
                   merge_with_other=[], descendants_dropped=[], objects_in_view=[], has_history=[])

    def at(frame):
        """这张画面里的泡泡团在表里的行号，面积大的在前。"""
        rows = np.flatnonzero(table["frame"] == frame)
        return rows[np.argsort(-table["area_um2"][rows], kind="stable")]

    for k in range(steps):
        first_frame, last_frame = k * frames_per_step, (k + 1) * frames_per_step
        now, later = at(first_frame), at(last_frame)
        earlier = {int(table["id"][row]): row for row in at(first_frame - frames_per_step)} if k > 0 else {}
        share = carried(owners[k], owners[k + 1], bubbles)
        size = {int(table["id"][row]): bubbles[owners[k + 1] == table["id"][row]].sum() for row in later}
        radius = table["eq_diam_um"][now] / 2
        for rank, main in enumerate(now[:mains]):
            gap = np.hypot(table["along_um"][now] - table["along_um"][main], table["across_um"][now] - table["across_um"][main]) - radius - radius[rank]
            gap[rank] = -np.inf  # 主要的团自己排第一
            order = np.argsort(gap, kind="stable")[:nodes]
            gap[rank] = 0.0
            chosen, ids = now[order], [int(i) for i in table["id"][now[order]]]
            missing = nodes - len(chosen)
            before = np.zeros((nodes, len(NUMBERS) + 2), np.float32)
            before[:len(chosen), :len(NUMBERS)] = np.column_stack([table[name][chosen] for name in NUMBERS])
            has_move = np.zeros(nodes, bool)
            for node, (i, row) in enumerate(zip(ids, chosen)):  # 上一步挪了多少：同一个编号在上一步开始时的位置
                if i in earlier:
                    has_move[node] = True
                    before[node, len(NUMBERS):] = (table["along_um"][row] - table["along_um"][earlier[i]],
                                                   table["across_um"][row] - table["across_um"][earlier[i]])
            descendants = [row for row in later if ids[0] in share.get(int(table["id"][row]), ())]
            kept = descendants[:slots_out]
            after, after_extra = np.zeros((slots_out, len(NUMBERS)), np.float32), np.zeros((slots_out, len(EXTRAS)), np.float32)
            after_from, after_id = np.zeros((slots_out, nodes), np.float32), np.zeros(slots_out, np.int32)
            if kept:
                after[:len(kept)] = np.column_stack([table[name][kept] for name in NUMBERS])
                after_extra[:len(kept)] = np.column_stack([table[name][kept] for name in EXTRAS])
                after_id[:len(kept)] = table["id"][kept]
            for slot, row in enumerate(kept):
                came = share[int(table["id"][row])]
                after_from[slot, :len(ids)] = [came.get(i, 0) / size[int(table["id"][row])] for i in ids]
            arrived = sum(share[int(table["id"][row])][ids[0]] for row in descendants)
            columns["step"].append(k)
            columns["clump"].append(rank)
            columns["before"].append(before)
            columns["before_mask"].append(np.arange(nodes) < len(chosen))
            columns["before_id"].append(np.pad(np.array(ids, np.int32), (0, missing)))
            columns["before_has_move"].append(has_move)
            columns["before_extra"].append(np.pad(np.column_stack([table[name][chosen] for name in EXTRAS]).astype(np.float32), ((0, missing), (0, 0))))
            columns["before_gap_um"].append(np.pad(gap[order].astype(np.float32), (0, missing)))
            columns["after"].append(after)
            columns["after_mask"].append(np.arange(slots_out) < len(kept))
            columns["after_id"].append(after_id)
            columns["after_from"].append(after_from)
            columns["after_extra"].append(after_extra)
            columns["lost"].append(not descendants)
            columns["unseen_fraction"].append(1.0 - arrived / max(bubbles[owners[k] == ids[0]].sum(), 1))
            columns["split"].append(len(descendants) > 1)
            columns["merge"].append(any(set(share[int(table["id"][row])]) & set(ids[1:]) for row in descendants))
            columns["merge_with_other"].append(any(set(share[int(table["id"][row])]) - set(ids) for row in descendants))
            columns["descendants_dropped"].append(len(descendants) - len(kept))
            columns["objects_in_view"].append(len(now))
            columns["has_history"].append(k > 0)
    kinds = dict(step=np.int32, clump=np.int32, unseen_fraction=np.float32, descendants_dropped=np.int32, objects_in_view=np.int32)
    return {name: np.array(values, dtype=kinds.get(name)) for name, values in columns.items()}


def from_run(objects, owners, bubbles, view_centre_y_m, camera, steps, frames_per_step, clumps_in, slots_out, view_at_m=None):
    """一条运行的样本（steps 步）。返回 {数组名: 数组}，第一维是步。

    owners：（步数 + 1）× 粒子，每一步开始（也就是上一步结束）那张画面里每个粒子属于哪个团；bubbles：每个粒子代表几个泡；
    view_at_m：每张画面拍的时候画面挪开了多少（device_units）。
    """
    table = device_units(objects, view_centre_y_m, camera, view_at_m)
    out = dict(
        before=np.zeros((steps, clumps_in, len(NUMBERS) + 2), np.float32), before_mask=np.zeros((steps, clumps_in), bool),
        before_id=np.zeros((steps, clumps_in), np.int32), before_has_move=np.zeros((steps, clumps_in), bool),
        before_extra=np.zeros((steps, clumps_in, len(EXTRAS)), np.float32),
        after=np.zeros((steps, slots_out, len(NUMBERS)), np.float32), after_mask=np.zeros((steps, slots_out), bool),
        after_id=np.zeros((steps, slots_out), np.int32), after_from=np.zeros((steps, slots_out, clumps_in), np.float32),
        after_extra=np.zeros((steps, slots_out, len(EXTRAS)), np.float32),
        lost=np.zeros((steps, clumps_in), bool), unseen_fraction=np.zeros((steps, clumps_in), np.float32),
        split=np.zeros(steps, bool), merge=np.zeros(steps, bool),
        merge_with_other=np.zeros(steps, bool), descendants_dropped=np.zeros(steps, np.int32),
        objects_in_view=np.zeros(steps, np.int32), outside_area_um2=np.zeros(steps, np.float32),
        has_history=np.arange(steps) > 0,
    )

    def at(frame):
        """这张画面里的泡泡团在表里的行号，面积大的在前。"""
        rows = np.flatnonzero(table["frame"] == frame)
        return rows[np.argsort(-table["area_um2"][rows], kind="stable")]

    for k in range(steps):
        first_frame, last_frame = k * frames_per_step, (k + 1) * frames_per_step
        now, later = at(first_frame), at(last_frame)
        chosen = now[:clumps_in]
        ids = table["id"][chosen]
        out["objects_in_view"][k] = len(now)
        out["outside_area_um2"][k] = table["area_um2"][now[clumps_in:]].sum()
        out["before_mask"][k, :len(chosen)] = True
        out["before_id"][k, :len(chosen)] = ids
        out["before"][k, :len(chosen), :len(NUMBERS)] = np.column_stack([table[name][chosen] for name in NUMBERS])
        out["before_extra"][k, :len(chosen)] = np.column_stack([table[name][chosen] for name in EXTRAS])
        if k > 0:  # 上一步挪了多少：同一个编号在上一步开始时的位置
            earlier = at(first_frame - frames_per_step)
            where = {int(i): row for i, row in zip(table["id"][earlier], earlier)}
            for slot, (i, row) in enumerate(zip(ids, chosen)):
                if int(i) in where:
                    out["before_has_move"][k, slot] = True
                    out["before"][k, slot, len(NUMBERS):] = (table["along_um"][row] - table["along_um"][where[int(i)]],
                                                             table["across_um"][row] - table["across_um"][where[int(i)]])

        share = carried(owners[k], owners[k + 1], bubbles)
        wanted = [int(i) for i in ids]
        descendants = [row for row in later if set(share.get(int(table["id"][row]), ())) & set(wanted)]
        kept = descendants[:slots_out]
        out["descendants_dropped"][k] = len(descendants) - len(kept)
        out["after_mask"][k, :len(kept)] = True
        if kept:
            out["after_id"][k, :len(kept)] = table["id"][kept]
            out["after"][k, :len(kept)] = np.column_stack([table[name][kept] for name in NUMBERS])
            out["after_extra"][k, :len(kept)] = np.column_stack([table[name][kept] for name in EXTRAS])
        # 每个由它们变来的团里，来自 4 个之中每一个的泡数；以及这个团一共有几个泡
        came = np.array([[share[int(table["id"][row])].get(i, 0) for i in wanted] for row in descendants],
                        dtype=float).reshape(len(descendants), len(wanted))
        size = np.array([bubbles[owners[k + 1] == table["id"][row]].sum() for row in descendants], dtype=float)
        out["after_from"][k, :len(kept), :len(wanted)] = came[:len(kept)] / size[:len(kept), None]
        had = np.array([bubbles[owners[k] == i].sum() for i in wanted], dtype=float)
        out["lost"][k, :len(wanted)] = came.sum(axis=0) == 0
        out["unseen_fraction"][k, :len(wanted)] = 1.0 - came.sum(axis=0) / np.maximum(had, 1.0)
        out["split"][k] = bool(((came > 0).sum(axis=0) > 1).any())
        out["merge"][k] = bool(((came > 0).sum(axis=1) > 1).any())
        out["merge_with_other"][k] = any(set(share[int(table["id"][row])]) - set(wanted) for row in descendants)
    return out
