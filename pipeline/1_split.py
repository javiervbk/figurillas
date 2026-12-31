"""Splits the photographs 80/20 into corpus and queries (fixed seed)."""
import random

from figurines.config import CORPUS_SHARE, PHOTOGRAPHS, SPLIT_SEED, WORK


def main():
    names = sorted(p.name for p in PHOTOGRAPHS.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.seed(SPLIT_SEED)
    random.shuffle(names)
    cut = int(len(names) * CORPUS_SHARE)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "split_corpus.txt").write_text("\n".join(names[:cut]) + "\n", encoding="utf-8")
    (WORK / "split_query.txt").write_text("\n".join(names[cut:]) + "\n", encoding="utf-8")
    print(f"{len(names)} photographs: {cut} corpus, {len(names) - cut} query")


if __name__ == "__main__":
    main()
