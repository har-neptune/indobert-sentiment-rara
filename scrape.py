"""Ambil komentar YouTube ke data/komentar.csv tanpa menyimpan nama akun."""
import csv
import re
from itertools import islice
from pathlib import Path

from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader

VIDEO_IDS = ["5sl7OtOTNcE", "NvJFgw9IeLE", "0y7IKG6HnwA", "wVzPnnpSvtQ"]
MAKS_PER_VIDEO = 1000
OUTPUT = Path("data/komentar.csv")


def bersihkan(teks: str) -> str:
    teks = re.sub(r"https?://\S+|@[\w.\-]+", " ", teks)
    return " ".join(teks.split())


def main() -> None:
    # Jangan menimpa file yang mungkin sudah dilabeli.
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} sudah ada. Pindahkan dulu jika ingin mengambil ulang.")

    downloader = YoutubeCommentDownloader()
    OUTPUT.parent.mkdir(exist_ok=True)
    sudah_ada = set()
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "text", "label"])
        for video_id in VIDEO_IDS:
            url = f"https://www.youtube.com/watch?v={video_id}"
            komentar = downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)
            jumlah = 0
            for item in islice(komentar, MAKS_PER_VIDEO):
                teks = bersihkan(item["text"])
                if not teks or teks.lower() in sudah_ada:
                    continue
                sudah_ada.add(teks.lower())
                writer.writerow([video_id, teks, ""])
                jumlah += 1
            print(f"{video_id}: {jumlah} komentar")


if __name__ == "__main__":
    main()
