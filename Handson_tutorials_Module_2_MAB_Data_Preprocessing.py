# =============================================================================
# Title  : MODULE 2: DATA PREPROCESSING
# Sub    : HANDS-ON TUTORIALS
# Course : MATH 576: DATA MINING AND VISUALIZATION
# Author : M. A. BOATENG (Ph.D., MIMA)
# Email  : maboateng24@gmail.com
# =============================================================================


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# 4.1  DATA QUALITY ISSUES
# -----------------------------------------------------------------------------
# Refer to slides: noise, outliers, missing values, duplicate data.
# Dataset: Breast Cancer Wisconsin (UCI ML Repository).
# =============================================================================

import pandas as pd
data = pd.read_csv('https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data', header=None)
data.columns = ['Sample code', 'Clump Thickness', 'Uniformity of Cell Size', 'Uniformity of Cell Shape',
                'Marginal Adhesion', 'Single Epithelial Cell Size', 'Bare Nuclei', 'Bland Chromatin',
                'Normal Nucleoli', 'Mitoses', 'Class']

data = data.drop(['Sample code'], axis=1)   # Drop ID column — not needed for analysis
print('Number of instances = %d' % (data.shape[0]))
print('Number of attributes = %d' % (data.shape[1]))
data.head()


# -----------------------------------------------------------------------------
# 4.1.1  MISSING VALUES
# -----------------------------------------------------------------------------
# See slides: approaches — imputation vs. deletion.
# Here, '?' encodes missing entries; convert to NaN first, then count per column.
# -----------------------------------------------------------------------------

import numpy as np

data = data.replace('?', np.NaN)   # Replace '?' with NaN so pandas can detect them

print('Number of instances = %d' % (data.shape[0]))
print('Number of attributes = %d' % (data.shape[1]))

print('Number of missing values:')
for col in data.columns:
    print('\t%s: %d' % (col, data[col].isna().sum()))


# Approach 1: Replace missing values with the column median.
# Only 'Bare Nuclei' has missing values — compare rows 20-24 before and after.

data2 = data['Bare Nuclei']

print('Before replacing missing values:')
print(data2[20:25])
data2 = data2.fillna(data2.median())   # Impute with median

print('\nAfter replacing missing values:')
print(data2[20:25])


# Approach 2: Drop all rows containing any missing value.

print('Number of rows in original data = %d' % (data.shape[0]))

data2 = data.dropna()
print('Number of rows after discarding missing values = %d' % (data2.shape[0]))


# -----------------------------------------------------------------------------
# 4.1.2  OUTLIERS
# -----------------------------------------------------------------------------
# See slides: boxplot detection, Z-score removal.
# Convert 'Bare Nuclei' to numeric first — it was read as string due to '?'.
# -----------------------------------------------------------------------------

data2 = data.drop(['Class'], axis=1)
data2['Bare Nuclei'] = pd.to_numeric(data2['Bare Nuclei'])
data2.boxplot(figsize=(20, 3))   # Dots beyond whiskers = outliers


# Standardise each column to get Z-scores.
# NaN values are unaffected by this step.

Z = (data2 - data2.mean()) / data2.std()
Z[20:25]


# Remove rows where any attribute has Z > 3 or Z <= -3.

print('Number of rows before discarding outliers = %d' % (Z.shape[0]))

Z2 = Z.loc[((Z > -3).sum(axis=1) == 9) & ((Z <= 3).sum(axis=1) == 9), :]
print('Number of rows after discarding missing values = %d' % (Z2.shape[0]))


# -----------------------------------------------------------------------------
# 4.1.3  DUPLICATE DATA
# -----------------------------------------------------------------------------
# See slides: deduplication.
# duplicated() returns True for every row that is an exact copy of an earlier row.
# -----------------------------------------------------------------------------

dups = data.duplicated()
print('Number of duplicate rows = %d' % (dups.sum()))
data.loc[[11, 28]]   # Example: rows 11 and 28 are identical


# Remove all duplicate rows; keep only the first occurrence.

print('Number of rows before discarding duplicates = %d' % (data.shape[0]))
data2 = data.drop_duplicates()
print('Number of rows after discarding duplicates = %d' % (data2.shape[0]))


# =============================================================================
# 4.2  AGGREGATION
# -----------------------------------------------------------------------------
# See slides: granularity, variance reduction.
# Dataset: daily precipitation at Detroit Metro Airport (DTW_prec.csv).
# Daily → Monthly → Annual to observe how aggregation smooths the series.
# =============================================================================

daily = pd.read_csv('DTW_prec.csv', header='infer')
daily.index = pd.to_datetime(daily['DATE'])
daily = daily['PRCP']
ax = daily.plot(kind='line', figsize=(15, 3))
ax.set_title('Daily Precipitation (variance = %.4f)' % (daily.var()))


# Group by month — notice the series becomes smoother and variance drops.

monthly = daily.groupby(pd.Grouper(freq='M')).sum()
ax = monthly.plot(kind='line', figsize=(15, 3))
ax.set_title('Monthly Precipitation (variance = %.4f)' % (monthly.var()))


# Group by year — further smoothing at the coarsest granularity.

annual = daily.groupby(pd.Grouper(freq='Y')).sum()
ax = annual.plot(kind='line', figsize=(15, 3))
ax.set_title('Annual Precipitation (variance = %.4f)' % (annual.var()))


# =============================================================================
# 4.3  SAMPLING
# -----------------------------------------------------------------------------
# See slides: without replacement vs. with replacement (bootstrapping).
# Applied here to the breast cancer dataset.
# =============================================================================

data.head()   # Quick look at the data before sampling


# Sample exactly 3 rows — without replacement.

sample = data.sample(n=3)
sample


# Sample 1% of the data — without replacement.
# random_state fixes the seed for reproducibility.

sample = data.sample(frac=0.01, random_state=1)
sample


# Sample 1% with replacement — duplicates are possible.
# Increase frac (e.g. 0.5) to observe repeated rows.

sample = data.sample(frac=0.01, replace=True, random_state=1)
sample


# =============================================================================
# 4.4  DISCRETIZATION
# -----------------------------------------------------------------------------
# See slides: equal-width vs. equal-depth (frequency) binning.
# Applied to 'Clump Thickness' — a continuous attribute.
# =============================================================================

# Plot the distribution first, then inspect raw value counts.

data['Clump Thickness'].hist(bins=10)
data['Clump Thickness'].value_counts(sort=False)


# Equal-width: cut() divides the value range into 4 equal-width intervals.

bins = pd.cut(data['Clump Thickness'], 4)
bins.value_counts(sort=False)


# Equal-depth: qcut() creates 4 bins each holding roughly the same number of points.

bins = pd.qcut(data['Clump Thickness'], 4)
bins.value_counts(sort=False)


# =============================================================================
# 4.5  PRINCIPAL COMPONENT ANALYSIS (PCA)
# -----------------------------------------------------------------------------
# *** THIS SECTION WILL BE TOUCHED ON IN A LATER SESSION ***
#
# See slides (later session): dimensionality reduction, linear combinations,
# orthogonal components, maximum variance projection.
# Dataset: 16 food images (burger, drink, pasta, chicken), 111×111 px RGB,
# flattened to 36,963 features → projected onto 2 principal components.
# =============================================================================

# import matplotlib.pyplot as plt
# import matplotlib.image as mpimg
# import numpy as np
#
# numImages = 16
# fig = plt.figure(figsize=(7,7))
# imgData = np.zeros(shape=(numImages,36963))
#
# for i in range(1,numImages+1):
#     filename = 'pics/Picture'+str(i)+'.jpg'
#     img = mpimg.imread(filename)
#     ax = fig.add_subplot(4,4,i)
#     plt.imshow(img)
#     plt.axis('off')
#     ax.set_title(str(i))
#     imgData[i-1] = np.array(img.flatten()).reshape(1,img.shape[0]*img.shape[1]*img.shape[2])


# Fit PCA and project all images onto the first 2 principal components.
# Results stored in a DataFrame named 'projected'.

# import pandas as pd
# from sklearn.decomposition import PCA
#
# numComponents = 2
# pca = PCA(n_components=numComponents)
# pca.fit(imgData)
#
# projected = pca.transform(imgData)
# projected = pd.DataFrame(projected,columns=['pc1','pc2'],index=range(1,numImages+1))
# projected['food'] = ['burger', 'burger','burger','burger','drink','drink','drink','drink',
#                       'pasta', 'pasta', 'pasta', 'pasta', 'chicken', 'chicken', 'chicken', 'chicken']
# projected


# Scatter plot of pc1 vs pc2 — observe clustering by food category.
# Burgers, drinks, and pastas separate well; chicken is harder to discriminate.

# import matplotlib.pyplot as plt
#
# colors = {'burger':'b', 'drink':'r', 'pasta':'g', 'chicken':'k'}
# markerTypes = {'burger':'+', 'drink':'x', 'pasta':'o', 'chicken':'s'}
#
# for foodType in markerTypes:
#     d = projected[projected['food']==foodType]
#     plt.scatter(d['pc1'],d['pc2'],c=colors[foodType],s=60,marker=markerTypes[foodType])


# =============================================================================
# 4.6  SUMMARY
# -----------------------------------------------------------------------------
# Topics covered in this session:
#   - Missing values  : imputation (median) and deletion (dropna)
#   - Outliers        : boxplot detection, Z-score filtering
#   - Duplicates      : duplicated() and drop_duplicates()
#   - Aggregation     : daily → monthly → annual (Grouper)
#   - Sampling        : with and without replacement (sample)
#   - Discretization  : equal-width (cut) and equal-depth (qcut)
#   - PCA             : covered in a later session
#
# References:
#   1. Lichman, M. (2013). UCI ML Repository [http://archive.ics.uci.edu/ml].
#   2. Mangasarian & Wolberg (1990). SIAM News, 23(5), pp 1 & 18.
#   3. Wolberg & Mangasarian (1990). PNAS, 87, pp 9193-9196.
#   4. Climate Data Online [https://www.ncdc.noaa.gov/cdo-web/].
# =============================================================================