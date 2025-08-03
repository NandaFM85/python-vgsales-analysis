import matplotlib.pyplot as plt

# Data penjualan (dalam jutaan)
regions = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales']
sales = [4459, 2486, 1313, 805]

# Warna untuk tiap region
colors = ['red', 'blue', 'green', 'orange']

# Membuat figure dengan 2 subplot: bar chart dan pie chart
fig, axs = plt.subplots(1, 2, figsize=(12, 6))

# Subplot 1: Bar chart
axs[0].bar(regions, sales, color=colors)
axs[0].set_title('Total Sales by Region')
axs[0].set_xlabel('Region')
axs[0].set_ylabel('Total Sales (millions)')

# Subplot 2: Pie chart
axs[1].pie(
    sales, 
    labels=regions, 
    autopct='%1.1f%%', 
    colors=['pink', 'goldenrod', 'mediumseagreen', 'turquoise']
)
axs[1].set_title('Sales Distribution by Region')

# Menampilkan plot
plt.tight_layout()
plt.show()
