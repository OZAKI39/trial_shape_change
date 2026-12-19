"""顺带的小改动的核对：整段检验重跑以后，原有的数组和 JSON 是不是逐位不变。

用法：python data/20261219_run_scripts/same_check_holds.py BEFORE_DIR CURVE_DIR
BEFORE_DIR/<runs100_seed0 …>/ 里是重跑之前备份的 CHECK_HOLDS_SCOPE.json、.npz；CURVE_DIR/field_no_plates_shape_net_<同名>/ 里是重跑以后的。
原来 npz 里的每个数组在新的里都要有、逐个数相同（空值对空值算相同）；JSON 整个相同。打印每个文件夹的结果和新多出来的数组名；
有一处不同就以 1 退出。
"""

import json
import sys
from pathlib import Path

import numpy as np


def main(before_dir, curve_dir):
    every = True
    for folder in sorted(Path(before_dir).iterdir()):
        now = Path(curve_dir) / f"field_no_plates_shape_net_{folder.name}"
        old, new = np.load(folder / "CHECK_HOLDS_SCOPE.npz"), np.load(now / "CHECK_HOLDS_SCOPE.npz")
        different = [key for key in old.files if key not in new.files or not np.array_equal(old[key], new[key], equal_nan=old[key].dtype.kind == "f")]
        same_json = json.loads((folder / "CHECK_HOLDS_SCOPE.json").read_text()) == json.loads((now / "CHECK_HOLDS_SCOPE.json").read_text())
        every = every and not different and same_json
        print(folder.name, "arrays identical" if not different else f"DIFFERENT: {different}", "| JSON identical" if same_json else "| JSON DIFFERENT",
              "| new arrays:", sorted(set(new.files) - set(old.files)))
    print("ALL_IDENTICAL" if every else "SOME_DIFFERENT")
    return 0 if every else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
