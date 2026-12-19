"""評価セットの読み込みと、正解ブロック（gold）の解決

評価セットは 1 行 1 問の JSONL。

    {"id": "t01", "split": "test", "kind": "数字・期限", "question": "...",
     "answerable": true,
     "required": [["2027年2月1日", "2月1日"], ["17:00", "17時"]],   # グループはすべて必要。グループ内はどれか1つ
     "forbidden": ["..."],                                           # 1 つでも含めば不正解
     "conditional": [{"if_any": ["branch -D"], "then_any": ["補足"]}],  # if を含むなら then のどれかも必要
     "evidence": [{"material": "受講の手引き", "text": "2027年2月1日"}]}  # gold を引くための文字列

文字列の照合は normalize() のあと（NFKC・小文字化・空白除去）の部分一致で行う。
"""

import hashlib
import json
import sqlite3
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path


def normalize(text: str) -> str:
    """照合用に正規化する。全角・半角をそろえ、小文字にし、空白をすべて取る。"""
    folded = unicodedata.normalize("NFKC", text).lower()
    return "".join(folded.split())


@dataclass(frozen=True)
class Evidence:
    text: str
    material: str = ""


@dataclass(frozen=True)
class Conditional:
    if_any: tuple[str, ...]
    then_any: tuple[str, ...]


@dataclass(frozen=True)
class EvalItem:
    id: str
    split: str
    kind: str
    question: str
    answerable: bool
    required: tuple[tuple[str, ...], ...]
    forbidden: tuple[str, ...] = ()
    conditional: tuple[Conditional, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    # 根拠 1 つごとの正解ブロックの集合。回をまたぐ問は根拠が複数あり、そのすべてが要る
    gold_groups: tuple[frozenset[str], ...] = ()

    @property
    def gold_block_ids(self) -> frozenset[str]:
        """いずれかの根拠の正解ブロック（引用の正しさはこれで見る）"""
        return frozenset().union(*self.gold_groups)


class DatasetError(ValueError):
    """評価セットの形が正しくない"""


def _parse_item(raw: dict, where: str) -> EvalItem:
    try:
        required = tuple(tuple(group) for group in raw["required"])
        item = EvalItem(
            id=raw["id"],
            split=raw["split"],
            kind=raw.get("kind", ""),
            question=raw["question"],
            answerable=bool(raw.get("answerable", True)),
            required=required,
            forbidden=tuple(raw.get("forbidden", ())),
            conditional=tuple(
                Conditional(tuple(c["if_any"]), tuple(c["then_any"]))
                for c in raw.get("conditional", ())
            ),
            evidence=tuple(
                Evidence(text=e["text"], material=e.get("material", ""))
                for e in raw.get("evidence", ())
            ),
            gold_groups=tuple(frozenset(g) for g in raw.get("gold_groups", ())),
        )
    except (KeyError, TypeError) as e:
        raise DatasetError(f"{where}: 必要なキーがない、または形が違う: {e}") from e
    if not item.required or any(not group for group in item.required):
        raise DatasetError(f"{where}: required は空でないグループの並びにする")
    if item.split not in ("dev", "test", "sample"):
        raise DatasetError(f"{where}: split は dev / test / sample のどれか: {item.split}")
    return item


def load_items(*paths: Path) -> list[EvalItem]:
    """JSONL を読み、EvalItem の並びを返す。id の重複は誤りとする。"""
    items: list[EvalItem] = []
    seen: set[str] = set()
    for path in paths:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            item = _parse_item(json.loads(line), f"{path.name}:{n}")
            if item.id in seen:
                raise DatasetError(f"{path.name}:{n}: id が重複している: {item.id}")
            seen.add(item.id)
            items.append(item)
    return items


def file_sha256(path: Path) -> str:
    """評価セットを固定したことを示す指紋。中身を公開せずに、変えていないことだけを示せる。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


GoldGroups = tuple[frozenset[str], ...]


def read_gold(
    path: Path, fingerprints: dict[str, str], items: list[EvalItem]
) -> dict[str, GoldGroups]:
    """選択した評価セットに対応する正解だけを検証する。dev 単独の再採点も可能。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    stale = f"{path.name}: 評価セットと正解が一致しません。gold を作り直してください"
    if not isinstance(payload, dict) or not isinstance(payload.get("datasets"), dict):
        raise DatasetError(stale)
    if any(payload["datasets"].get(k) != v for k, v in fingerprints.items()):
        raise DatasetError(stale)
    raw = payload.get("gold")
    if not isinstance(raw, dict):
        raise DatasetError(stale)
    gold = {}
    for item in items:
        groups = raw.get(item.id)
        if (
            not isinstance(groups, list)
            or len(groups) != len(item.evidence)
            or (item.answerable and not groups)
            or any(
                not isinstance(g, list)
                or not g
                or any(not isinstance(b, str) or not b.strip() for b in g)
                for g in groups
            )
        ):
            raise DatasetError(f"{item.id}: {stale}")
        gold[item.id] = tuple(frozenset(g) for g in groups)
    return gold


@dataclass(frozen=True)
class GoldResolution:
    gold: dict[str, GoldGroups]
    # 根拠の文字列が 1 つも見つからなかったもの（評価セットの書き誤りの手がかり）: (id, 根拠)
    unmatched: list[tuple[str, Evidence]]


def resolve_gold(items: list[EvalItem], index_path: Path) -> GoldResolution:
    """根拠ごとに、その文字列を含む表示対象の教材のブロックを gold とする。

    同じ事実が複数のスライド（講義資料と予習用など）に載るので、1 つの根拠の gold は複数ブロックになりうる。
    material を書いたときは、教材のタイトル（正規化後）にその文字列を含むものに絞る。
    """
    conn = sqlite3.connect(f"file:{index_path.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT b.id, m.title, b.content FROM blocks b "
            "JOIN materials m ON m.id = b.material_id WHERE m.visible = 1"
        ).fetchall()
    finally:
        conn.close()
    blocks = [
        (str(block_id), normalize(title), normalize(content)) for block_id, title, content in rows
    ]

    gold: dict[str, GoldGroups] = {}
    unmatched: list[tuple[str, Evidence]] = []
    for item in items:
        groups: list[frozenset[str]] = []
        for evidence in item.evidence:
            text = normalize(evidence.text)
            material = normalize(evidence.material)
            hits = frozenset(
                block_id
                for block_id, title, content in blocks
                if text in content and (not material or material in title)
            )
            if hits:
                groups.append(hits)
            else:
                unmatched.append((item.id, evidence))
        gold[item.id] = tuple(groups)
    return GoldResolution(gold=gold, unmatched=unmatched)


def with_gold(items: list[EvalItem], gold: dict[str, GoldGroups]) -> list[EvalItem]:
    """gold を埋めた EvalItem を返す（gold にない id は元のまま）。"""
    return [replace(item, gold_groups=gold.get(item.id, item.gold_groups)) for item in items]
