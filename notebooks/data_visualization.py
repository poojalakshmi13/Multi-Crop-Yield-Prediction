# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Data Visualization (EDA)
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# ============================================
# LOAD CLEANED DATASET
# ============================================
df = pd.read_csv('../outputs/cleaned_crop_yield.csv')
print(f"✅ Cleaned dataset loaded — Shape: {df.shape}")

# ============================================
# CHART 1 — YEAR-WISE YIELD TREND
# ============================================
print("\nGenerating Chart 1 — Year-wise Yield Trend...")
yearly_yield = df.groupby('Crop_Year')['Yield'].mean().reset_index()

plt.figure(figsize=(14, 5))
plt.plot(yearly_yield['Crop_Year'], yearly_yield['Yield'],
         marker='o', color='green', linewidth=2, markersize=5)
plt.title('Year-wise Average Crop Yield Trend (1997–2020)', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Average Yield (tonnes/hectare)')
plt.xticks(yearly_yield['Crop_Year'], rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/chart1_yearly_yield_trend.png', dpi=150)
plt.show()
print("✅ Chart 1 saved!")

# ============================================
# CHART 2 — TOP 10 CROPS BY AVERAGE YIELD
# ============================================
print("\nGenerating Chart 2 — Top 10 Crops by Yield...")
top_crops = df.groupby('Crop')['Yield'].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
bars = plt.bar(top_crops.index, top_crops.values, color='steelblue', edgecolor='black')
plt.title('Top 10 Crops by Average Yield', fontsize=14, fontweight='bold')
plt.xlabel('Crop')
plt.ylabel('Average Yield (tonnes/hectare)')
plt.xticks(rotation=45, ha='right')
for bar, val in zip(bars, top_crops.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.2f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('../outputs/chart2_top10_crops_yield.png', dpi=150)
plt.show()
print("✅ Chart 2 saved!")

# ============================================
# CHART 3 — STATE-WISE AVERAGE YIELD
# ============================================
print("\nGenerating Chart 3 — State-wise Yield...")
state_yield = df.groupby('State')['Yield'].mean().sort_values(ascending=False)

plt.figure(figsize=(16, 6))
bars = plt.bar(state_yield.index, state_yield.values,
               color='darkorange', edgecolor='black')
plt.title('State-wise Average Crop Yield', fontsize=14, fontweight='bold')
plt.xlabel('State')
plt.ylabel('Average Yield (tonnes/hectare)')
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig('../outputs/chart3_statewise_yield.png', dpi=150)
plt.show()
print("✅ Chart 3 saved!")

# ============================================
# CHART 4 — SEASON-WISE YIELD DISTRIBUTION
# ============================================
print("\nGenerating Chart 4 — Season-wise Yield Distribution...")
season_yield = df.groupby('Season')['Yield'].mean().sort_values(ascending=False)

plt.figure(figsize=(10, 5))
bars = plt.bar(season_yield.index, season_yield.values,
               color=['#2ecc71','#3498db','#e74c3c','#f39c12','#9b59b6','#1abc9c'],
               edgecolor='black')
plt.title('Season-wise Average Crop Yield', fontsize=14, fontweight='bold')
plt.xlabel('Season')
plt.ylabel('Average Yield (tonnes/hectare)')
for bar, val in zip(bars, season_yield.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.2f}', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('../outputs/chart4_seasonwise_yield.png', dpi=150)
plt.show()
print("✅ Chart 4 saved!")

# ============================================
# CHART 5 — RAINFALL VS YIELD
# ============================================
print("\nGenerating Chart 5 — Rainfall vs Yield...")
plt.figure(figsize=(10, 5))
plt.scatter(df['Annual_Rainfall'], df['Yield'],
            alpha=0.4, color='blue', edgecolors='none', s=15)
plt.title('Annual Rainfall vs Crop Yield', fontsize=14, fontweight='bold')
plt.xlabel('Annual Rainfall (normalized)')
plt.ylabel('Yield (tonnes/hectare)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/chart5_rainfall_vs_yield.png', dpi=150)
plt.show()
print("✅ Chart 5 saved!")

# ============================================
# CHART 6 — FERTILIZER VS YIELD
# ============================================
print("\nGenerating Chart 6 — Fertilizer vs Yield...")
plt.figure(figsize=(10, 5))
plt.scatter(df['Fertilizer'], df['Yield'],
            alpha=0.4, color='green', edgecolors='none', s=15)
plt.title('Fertilizer Usage vs Crop Yield', fontsize=14, fontweight='bold')
plt.xlabel('Fertilizer (normalized)')
plt.ylabel('Yield (tonnes/hectare)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/chart6_fertilizer_vs_yield.png', dpi=150)
plt.show()
print("✅ Chart 6 saved!")

# ============================================
# CHART 7 — PESTICIDE VS YIELD
# ============================================
print("\nGenerating Chart 7 — Pesticide vs Yield...")
plt.figure(figsize=(10, 5))
plt.scatter(df['Pesticide'], df['Yield'],
            alpha=0.4, color='red', edgecolors='none', s=15)
plt.title('Pesticide Usage vs Crop Yield', fontsize=14, fontweight='bold')
plt.xlabel('Pesticide (normalized)')
plt.ylabel('Yield (tonnes/hectare)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/chart7_pesticide_vs_yield.png', dpi=150)
plt.show()
print("✅ Chart 7 saved!")

# ============================================
# CHART 8 — TEMPERATURE VS YIELD
# ============================================
print("\nGenerating Chart 8 — Temperature vs Yield...")
plt.figure(figsize=(10, 5))
plt.scatter(df['Avg_Temperature'], df['Yield'],
            alpha=0.4, color='purple', edgecolors='none', s=15)
plt.title('Average Temperature vs Crop Yield', fontsize=14, fontweight='bold')
plt.xlabel('Average Temperature (normalized)')
plt.ylabel('Yield (tonnes/hectare)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/chart8_temperature_vs_yield.png', dpi=150)
plt.show()
print("✅ Chart 8 saved!")

# ============================================
# CHART 9 — CORRELATION HEATMAP
# ============================================
print("\nGenerating Chart 9 — Correlation Heatmap...")
corr_cols = ['Yield', 'Annual_Rainfall', 'Fertilizer', 'Pesticide',
             'Avg_Temperature', 'Max_Temperature', 'Min_Temperature',
             'Area', 'Production']
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(10, 8))
im = plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks(range(len(corr_cols)), corr_cols, rotation=45, ha='right')
plt.yticks(range(len(corr_cols)), corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        plt.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                ha='center', va='center', fontsize=8,
                color='black' if abs(corr_matrix.iloc[i, j]) < 0.7 else 'white')
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/chart9_correlation_heatmap.png', dpi=150)
plt.show()
print("✅ Chart 9 saved!")

# ============================================
# CHART 10 — TOP 10 CROPS BY PRODUCTION
# ============================================
print("\nGenerating Chart 10 — Top 10 Crops by Production...")
top_production = df.groupby('Crop')['Production'].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
bars = plt.barh(top_production.index, top_production.values,
                color='teal', edgecolor='black')
plt.title('Top 10 Crops by Average Production', fontsize=14, fontweight='bold')
plt.xlabel('Average Production (normalized)')
plt.ylabel('Crop')
plt.tight_layout()
plt.savefig('../outputs/chart10_top10_crops_production.png', dpi=150)
plt.show()
print("✅ Chart 10 saved!")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*50)
print("📊 EDA COMPLETE — ALL 10 CHARTS GENERATED!")
print("="*50)
print("Charts saved in outputs/ folder:")
print("  chart1_yearly_yield_trend.png")
print("  chart2_top10_crops_yield.png")
print("  chart3_statewise_yield.png")
print("  chart4_seasonwise_yield.png")
print("  chart5_rainfall_vs_yield.png")
print("  chart6_fertilizer_vs_yield.png")
print("  chart7_pesticide_vs_yield.png")
print("  chart8_temperature_vs_yield.png")
print("  chart9_correlation_heatmap.png")
print("  chart10_top10_crops_production.png")
print("\n🎉 DATA VISUALIZATION COMPLETE!")