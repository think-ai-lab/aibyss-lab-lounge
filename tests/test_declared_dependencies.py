"""
test_declared_dependencies.py — コードが直接 import する外の部品が、pyproject.toml に書いてあるかを見る

WHY: 部品は、ほかの部品が連れてきただけでも import できてしまう。宣言が無いまま使っていると、連れてくる側が
     手放したときや、extra を選んで入れたときに、動かしている途中で初めて import に失敗する。
     ふだんのテストは全部の extra を入れて流すので、そこでは気づけない。だから import の行と宣言を突き合わせる。

全部の extra を入れた環境で流す（`uv run --frozen --all-extras pytest`）。入っていない部品は名前を引けず、赤になる。
"""

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "lab_lounge"

# 宣言が無くてよい部品。
# packaging: preflight が uv.lock の環境マーカーを読むときだけ使う。無ければ、その部品を「対象外」として先へ進む。
OPTIONAL = {"packaging"}


def _canonical(name: str) -> str:
    """部品の名前を、比べられる形にそろえる（PEP 503）。"""
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared() -> set[str]:
    """pyproject.toml に書いてある部品の名前。基本の依存と、全部の extra を合わせたもの。"""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    groups = [project["dependencies"], *project["optional-dependencies"].values()]
    # "redis[hiredis]>=5.0" から "redis" を取り出す。
    return {_canonical(re.match(r"[\w.-]+", requirement).group()) for group in groups for requirement in group}


def _direct_imports(root: Path) -> dict[str, list[str]]:
    """root の下の .py が import している外の部品を、先頭の名前 → 書いてある場所の一覧にして返す。

    関数の中の import も拾う。L2 は、使うときまで読み込まない部品が多い。
    """
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top != "lab_lounge" and top not in sys.stdlib_module_names:
                    found.setdefault(top, []).append(f"{path.name}:{node.lineno}")
    return found


def _undeclared(imports: dict[str, list[str]], declared: set[str]) -> dict[str, list[str]]:
    """宣言のどれにも当たらない import だけを残す。

    google のように、1 つの名前を複数の部品で分け合うものは、そのうちの 1 つが書いてあればよい。
    import の名前そのものが書いてあるときも、よいとする。中身を別の部品に分けて置く部品があるため
    （fastmcp 4 は、fastmcp-slim に置いている）。
    """
    owners = packages_distributions()
    return {
        module: places
        for module, places in imports.items()
        if not {_canonical(name) for name in (module, *owners.get(module, []))} & declared
    }


def test_every_direct_import_is_declared():
    """L2 が直接 import する部品は、どれかの extra（か基本の依存）に書いてある。"""
    missing = _undeclared(_direct_imports(SRC), _declared() | OPTIONAL)
    assert not missing, f"pyproject.toml に書いていない部品を import しています: {missing}"


def test_undeclared_import_is_reported(tmp_path):
    """見張りそのものの確かめ。関数の中の import も、入っていない部品も見つける。"""
    (tmp_path / "sample.py").write_text(
        "import json\n"
        "import redis.asyncio\n"
        "from . import neighbour\n"
        "def later():\n"
        "    from jsonschema import validate\n"
        "    import not_installed_part\n",
        encoding="utf-8",
    )
    imports = _direct_imports(tmp_path)
    assert imports == {"redis": ["sample.py:2"], "jsonschema": ["sample.py:5"], "not_installed_part": ["sample.py:6"]}
    assert set(_undeclared(imports, {"redis"})) == {"jsonschema", "not_installed_part"}
