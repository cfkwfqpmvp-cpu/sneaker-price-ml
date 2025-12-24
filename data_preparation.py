import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 5000

brands = np.array(["Nike", "Adidas", "New Balance", "Jordan"])
collab = rng.integers(0, 2, size=n)
brand = rng.choice(brands, size=n)

retail_price = rng.normal(170, 40, size=n).clip(60, 350)
days_since_release = rng.integers(1, 800, size=n)
stock = rng.integers(500, 50000, size=n)

brand_boost = np.where(brand == "Jordan", 80,
               np.where(brand == "Nike", 50,
               np.where(brand == "New Balance", 25, 10)))

rarity = (50000 - stock) / 50000
hype = 30 * collab + 60 * rarity + brand_boost
decay = 0.05 * days_since_release
noise = rng.normal(0, 25, size=n)

resale_price = (retail_price + hype - decay + noise).clip(40, 2000)

df = pd.DataFrame({
    "brand": brand,
    "collab": collab,
    "retail_price": retail_price.round(2),
    "days_since_release": days_since_release,
    "stock": stock,
    "resale_price": resale_price.round(2)
})

df.to_csv("sneakers.csv", index=False)
print("Wrote sneakers.csv with", len(df), "rows")

