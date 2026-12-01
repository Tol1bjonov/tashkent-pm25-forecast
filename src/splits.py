import pandas as pd

MAX_H = 72                                  # eng uzoq horizon (soat)
TEST_SEASONS = [2021, 2022, 2023, 2024]     # 2021/22 ... 2024/25


def walk_forward(index, gap_hours=MAX_H):
    """Har test mavsumi (Iyul-Iyun) uchun faqat undan oldingi ma'lumotda o'qitish.
    Train oxiri test boshidan gap_hours oldin tugaydi."""
    for s in TEST_SEASONS:
        start = pd.Timestamp(f"{s}-07-01", tz="UTC")
        end = pd.Timestamp(f"{s + 1}-07-01", tz="UTC")
        train = index < start - pd.Timedelta(hours=gap_hours)
        test = (index >= start) & (index < end)
        yield s, train, test
