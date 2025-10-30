import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import mean_squared_error, root_mean_squared_error

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import make_column_transformer, ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import lightgbm as lgbm


train_df = pd.read_csv('E:\\datasets\\housing\\train.csv')
test_df = pd.read_csv('E:\\datasets\\housing\\test.csv')

print(train_df.info())
print(train_df.describe())

null_columns = train_df.columns[train_df.isnull().any()].tolist()
print("Columns with null values:", null_columns)

train_df.dtypes[train_df.dtypes != 'object']

# Visualizing the distribution of SalePrice
plt.scatter(x='MSSubClass', y='SalePrice', data=train_df)
plt.xlabel('MSSubClass')
plt.ylabel('SalePrice')
plt.title('MSSubClass vs SalePrice')
#plt.show()
plt.close()
# Visualizing the relationship between LotFrontage and SalePrice
plt.scatter(x='LotFrontage', y='SalePrice', data=train_df)
plt.xlabel('LotFrontage')
plt.ylabel('SalePrice')
plt.title('LotFrontage vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in LotFrontage (id = 935, 1299)
print(train_df.query('LotFrontage > 300'))

# Visualizing the distribution of LotArea
plt.scatter(x='LotArea', y='SalePrice', data=train_df)
plt.xlabel('LotArea')
plt.ylabel('SalePrice')
plt.title('LotArea vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in LotArea (id = 250,314,336,452,707,1299)
print(train_df.query('LotArea > 60000'))

# Checking for outliers in LotArea using Z-score
print(pd.Series(stats.zscore(train_df['LotArea'])).sort_values().tail(10))

plt.scatter(x='OverallQual', y='SalePrice', data=train_df)
plt.xlabel('OverallQual')
plt.ylabel('SalePrice')
plt.title('OverallQual vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in OverallQual (id = 1299, 524)
print(train_df.query('OverallQual == 10'))

# Visualizing the distribution of OverallCond
plt.scatter(x='OverallCond', y='SalePrice', data=train_df)
plt.xlabel('OverallCond')
plt.ylabel('SalePrice')
plt.title('OverallCond vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in OverallCond (id = 379, 1182, 692)
print(train_df.query('OverallCond == 2'))
print(train_df.query('OverallCond == 5 & SalePrice > 700000'))
print(train_df.query('OverallCond == 6 & SalePrice > 700000'))

# Visualizing the distribution of YearBuilt
plt.scatter(x='YearBuilt', y='SalePrice', data=train_df)
plt.xlabel('YearBuilt')
plt.ylabel('SalePrice')
plt.title('YearBuilt vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in YearBuilt (id = 186, 692, 899, 1170, 1183)
print(train_df.query('YearBuilt < 1900 & SalePrice > 400000 | SalePrice > 600000'))

# Visualizing the distribution of YearRemodAdd
plt.scatter(x='YearRemodAdd', y='SalePrice', data=train_df)
plt.xlabel('YearRemodAdd')
plt.ylabel('SalePrice')
plt.title('YearRemodAdd vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in YearRemodAdd (id = 54, 314, 497)
print(train_df.query('YearRemodAdd < 1995 & SalePrice > 350000'))

# Visualizing the distribution of MasVnrArea
plt.scatter(x='MasVnrArea', y='SalePrice', data=train_df)
plt.xlabel('MasVnrArea')
plt.ylabel('SalePrice')
plt.title('MasVnrArea vs SalePrice')
#plt.show()
plt.close()

# Checking for outliers in MasVnrArea (id = 298, 692, 1183)
print(train_df.query('MasVnrArea > 1500 | SalePrice > 700000'))

# Visualizing the distribution of BsmtFinSF1
plt.scatter(x='BsmtFinSF1', y='SalePrice', data=train_df)
plt.xlabel('BsmtFinSF1')
plt.ylabel('SalePrice')
plt.title('BsmtFinSF1 vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in BsmtFinSF1 (id = 1299)
print(train_df.query('BsmtFinSF1 > 5000'))

# Visualizing the distribution of BsmtFinSF2
plt.scatter(x='BsmtFinSF2', y='SalePrice', data=train_df)
plt.xlabel('BsmtFinSF2')
plt.ylabel('SalePrice')
plt.title('BsmtFinSF2 vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in BsmtFinSF2 (id = 323, 441, 692, 1183)
print(train_df.query('BsmtFinSF2 > 1400 | SalePrice > 700000'))
print(train_df.query('BsmtFinSF2 > 400 & SalePrice > 500000'))


# Visualizing the distribution of TotalBsmtSF
plt.scatter(x='TotalBsmtSF', y='SalePrice', data=train_df)
plt.xlabel('TotalBsmtSF')
plt.ylabel('SalePrice')
plt.title('TotalBsmtSF vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in TotalBsmtSF (id = 692, 1183, 1299)
print(train_df.query('TotalBsmtSF > 6000 | SalePrice > 700000'))

# visualizing the distribution of BsmtUnfSF
plt.scatter(x='BsmtUnfSF', y='SalePrice', data=train_df)
plt.xlabel('BsmtUnfSF')
plt.ylabel('SalePrice')
plt.title('BsmtUnfSF vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in BsmtUnfSF (id = 692, 1183)
print(train_df.query('SalePrice > 700000'))

# Visualizing the distribution of 1stFlrSF
plt.scatter(x='1stFlrSF', y='SalePrice', data=train_df)
plt.xlabel('1stFlrSF')
plt.ylabel('SalePrice')
plt.title('1stFlrSF vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in 1stFlrSF (id = 692, 1183, 1299)
print(train_df.query('`1stFlrSF` > 4000 | SalePrice > 700000'))

# Visualizing the distribution of 2ndFlrSF
plt.scatter(x='2ndFlrSF', y='SalePrice', data=train_df)
plt.xlabel('2ndFlrSF')
plt.ylabel('SalePrice')
plt.title('2ndFlrSF vs SalePrice')
#plt.show()
plt.close()
# Checking for outliers in 2ndFlrSF (id = 1183)
print(train_df.query('`2ndFlrSF` > 2000'))

# Visualizing the distribution of LowQualFinSF
plt.scatter(x='LowQualFinSF', y='SalePrice', data=train_df)
plt.xlabel('LowQualFinSF')
plt.ylabel('SalePrice')
plt.title('LowQualFinSF vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in LowQualFinSF (id = 186)
print(train_df.query('LowQualFinSF > 500 & SalePrice > 400000'))

# Visualizing the distribution of GrLivArea
plt.scatter(x='GrLivArea', y='SalePrice', data=train_df)
plt.xlabel('GrLivArea')
plt.ylabel('SalePrice')
plt.title('GrLivArea vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in GrLivArea (id = 524, 1299)
print(train_df.query('GrLivArea > 4000 & SalePrice < 500000'))

# Visualizing the distribution of BsmtFullBath
plt.scatter(x='BsmtFullBath', y='SalePrice', data=train_df)
plt.xlabel('BsmtFullBath')
plt.ylabel('SalePrice')
plt.title('BsmtFullBath vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in BsmtFullBath (id = 739)
print(train_df.query('BsmtFullBath ==3'))

# Visualizing the distribution of BsmtHalfBath
plt.scatter(x='BsmtHalfBath', y='SalePrice', data=train_df)
plt.xlabel('BsmtHalfBath')
plt.ylabel('SalePrice')
plt.title('BsmtHalfBath vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in BsmtHalfBath (id = 598, 955)
print(train_df.query('BsmtHalfBath == 2'))

# Visualizing the distribution of FullBath
plt.scatter(x='FullBath', y='SalePrice', data=train_df)
plt.xlabel('FullBath')
plt.ylabel('SalePrice')
plt.title('FullBath vs SalePrice')
# plt.show()
plt.close()

# Visualizing the distribution of HalfBath
plt.scatter(x='HalfBath', y='SalePrice', data=train_df)
plt.xlabel('HalfBath')
plt.ylabel('SalePrice')
plt.title('HalfBath vs SalePrice')
# plt.show()
plt.close()

# Visualizing the distribution of BedroomAbvGr
plt.scatter(x='BedroomAbvGr', y='SalePrice', data=train_df)
plt.xlabel('BedroomAbvGr')
plt.ylabel('SalePrice')
plt.title('BedroomAbvGr vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in BedroomAbvGr (id = 636)
print(train_df.query('BedroomAbvGr > 7'))

# Visualizing the distribution of KitchenAbvGr
plt.scatter(x='KitchenAbvGr', y='SalePrice', data=train_df)
plt.xlabel('KitchenAbvGr')
plt.ylabel('SalePrice')
plt.title('KitchenAbvGr vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in KitchenAbvGr (id = 49, 810)
print(train_df.query('KitchenAbvGr == 3'))


# Visualizing the distribution of TotRmsAbvGrd
plt.scatter(x='TotRmsAbvGrd', y='SalePrice', data=train_df)
plt.xlabel('TotRmsAbvGrd')
plt.ylabel('SalePrice')
plt.title('TotRmsAbvGrd vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in TotRmsAbvGrd (id = 636)
print(train_df.query('TotRmsAbvGrd > 12'))

# Visualizing the distribution of Fireplaces
plt.scatter(x='Fireplaces', y='SalePrice', data=train_df)
plt.xlabel('Fireplaces')
plt.ylabel('SalePrice')
plt.title('Fireplaces vs SalePrice')
# plt.show()
plt.close()

# Visualizing the distribution of GarageYrBlt
plt.scatter(x='GarageYrBlt', y='SalePrice', data=train_df)
plt.xlabel('GarageYrBlt')
plt.ylabel('SalePrice')
plt.title('GarageYrBlt vs SalePrice')
# plt.show()
plt.close()

# Visualizing the distribution of GarageCars
plt.scatter(x='GarageCars', y='SalePrice', data=train_df)
plt.xlabel('GarageCars')
plt.ylabel('SalePrice')
plt.title('GarageCars vs SalePrice')
# plt.show()
plt.close()

# Visualizing the distribution of GarageArea
plt.scatter(x='GarageArea', y='SalePrice', data=train_df)
plt.xlabel('GarageArea')
plt.ylabel('SalePrice')
plt.title('GarageArea vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in GarageArea (id = 582, 1191, 1299)
print(train_df.query('GarageArea > 1300'))

# Visualizing the distribution of WoodDeckSF
plt.scatter(x='WoodDeckSF', y='SalePrice', data=train_df)
plt.xlabel('WoodDeckSF')
plt.ylabel('SalePrice')
plt.title('WoodDeckSF vs SalePrice')
# plt.show()
plt.close()

# Visualizing the distribution of OpenPorchSF
plt.scatter(x='OpenPorchSF', y='SalePrice', data=train_df)
plt.xlabel('OpenPorchSF')
plt.ylabel('SalePrice')
plt.title('OpenPorchSF vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in OpenPorchSF (id = 496)
print(train_df.query('OpenPorchSF > 500 & SalePrice < 100000'))

# Visualizing the distribution of EnclosedPorch
plt.scatter(x='EnclosedPorch', y='SalePrice', data=train_df)
plt.xlabel('EnclosedPorch')
plt.ylabel('SalePrice')
plt.title('EnclosedPorch vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in EnclosedPorch (id = 198)
print(train_df.query('EnclosedPorch > 500'))

# Visualizing the distribution of 3SsnPorch
plt.scatter(x='3SsnPorch', y='SalePrice', data=train_df)
plt.xlabel('3SsnPorch')
plt.ylabel('SalePrice')
plt.title('3SsnPorch vs SalePrice')
# plt.show()
plt.close()

# Checking for outliers in 3SsnPorch (id = 56, 206)
print(train_df.query('`3SsnPorch` > 400'))

# Visualizing the distribution of ScreenPorch
plt.scatter(x='ScreenPorch', y='SalePrice', data=train_df)
plt.xlabel('ScreenPorch')
plt.ylabel('SalePrice')
plt.title('ScreenPorch vs SalePrice')
# plt.show()
plt.close()
# Checking for outliers in ScreenPorch (id = 1328, 1387)
print(train_df.query('ScreenPorch > 400'))

# Visualizing the distribution of PoolArea
plt.scatter(x='PoolArea', y='SalePrice', data=train_df)
plt.xlabel('PoolArea')
plt.ylabel('SalePrice')
plt.title('PoolArea vs SalePrice')
# plt.show()
plt.close()

values = [54, 56, 186, 198, 206, 250, 298, 314, 323, 336, 379, 441, 452, 496, 524, 582, 
          598, 636, 692, 707, 739, 810, 899, 935, 955, 1182, 1183, 1191, 1299]

# Removing outliers based on the visualizations
train_df = train_df[~train_df.index.isin(values)]

# Checking for null values in the dataset
print(train_df.isnull().sum().sort_values(ascending=False).head(20))

# Checking unique values in Alley column
print(train_df['Alley'].unique())

# Filling missing values in Alley column with 'None'
train_df['Alley'] = train_df['Alley'].fillna('noAlley')
test_df['Alley'] = test_df['Alley'].fillna('noAlley')

sns.catplot(x='Alley', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by Alley Type')
# plt.show()
plt.close()

print(train_df['Fence'].unique())
# Filling missing values in Fence column with 'noFence'
train_df['Fence'] = train_df['Fence'].fillna('noFence')
test_df['Fence'] = test_df['Fence'].fillna('noFence')
sns.catplot(x='Fence', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by Fence Type')
# plt.show()
plt.close()

print(train_df['MasVnrType'].unique())

# Filling missing values in MasVnrType column with 'None'
train_df['MasVnrType'] = train_df['MasVnrType'].fillna('NoMasonry')
test_df['MasVnrType'] = test_df['MasVnrType'].fillna('NoMasonry')
sns.catplot(x='MasVnrType', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by MasVnrType')
# plt.show()
plt.close()

print(train_df['FireplaceQu'].unique())
# Filling missing values in FireplaceQu column with 'noFireplace'
train_df['FireplaceQu'] = train_df['FireplaceQu'].fillna('noFireplace')
test_df['FireplaceQu'] = test_df['FireplaceQu'].fillna('noFireplace')
sns.catplot(x='FireplaceQu', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by FireplaceQu')
# plt.show()
plt.close()

print(train_df['LotFrontage'].unique())
# Filling missing values in LotFrontage
train_df['LotFrontage'] = train_df['LotFrontage'].fillna(0)
test_df['LotFrontage'] = test_df['LotFrontage'].fillna(0)

print(train_df['GarageYrBlt'].corr(train_df['YearBuilt']))

# Filling missing values in GarageQual, GarageCond, GarageType, and GarageFinish with 'noGarage'
for col in ['GarageQual', 'GarageCond', 'GarageType', 'GarageFinish']:
    print(train_df[col].unique())
    train_df[col] = train_df[col].fillna('noGarage')
    test_df[col] = test_df[col].fillna('noGarage')

sns.catplot(x='GarageQual', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by GarageQual')
# plt.show()
plt.close()

sns.catplot(x='GarageCond', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by GarageCond')
# plt.show()
plt.close()

sns.catplot(x='GarageType', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by GarageType')
# plt.show()
plt.close()

sns.catplot(x='GarageFinish', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by GarageFinish')
# plt.show()
plt.close()

    
# Filling missing values in BsmtQual, BsmtCond, BsmtExposure, BsmtFinType1, and BsmtFinType2 with 'noBasement'
for col in ['BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2']:
    train_df[col] = train_df[col].fillna('noBasement')
    test_df[col] = test_df[col].fillna('noBasement')
sns.catplot(x='BsmtQual', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by BsmtQual')
# plt.show()
plt.close()

sns.catplot(x='BsmtCond', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by BsmtCond')
# plt.show()
plt.close()

sns.catplot(x='BsmtExposure', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by BsmtExposure')
# plt.show()
plt.close()

sns.catplot(x='BsmtFinType1', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by BsmtFinType1')
# plt.show()
plt.close()

sns.catplot(x='BsmtFinType2', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by BsmtFinType2')
# plt.show()
plt.close()

# Filling missing values in Electrical with 'SBrkr'
train_df['Electrical'] = train_df['Electrical'].fillna('SBrkr')
test_df['Electrical'] = test_df['Electrical'].fillna('SBrkr')
sns.catplot(x='Electrical', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by Electrical')
# plt.show()
plt.close()

# Filling missing values in MasVnrArea with 0
train_df['MasVnrArea'] = train_df['MasVnrArea'].fillna(0)
test_df['MasVnrArea'] = test_df['MasVnrArea'].fillna(0)
sns.catplot(x='MasVnrArea', y='SalePrice', data=train_df, kind='box')
plt.title('SalePrice by MasVnrArea')    
# plt.show()
plt.close()

train_df = train_df.drop(columns=['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'GarageYrBlt', 'GarageCond', 'BsmtFinType2'])
test_df = test_df.drop(columns=['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'GarageYrBlt', 'GarageCond', 'BsmtFinType2'])

# Houseage
train_df['HouseAge'] = train_df['YrSold'] - train_df['YearBuilt']
test_df['HouseAge'] = test_df['YrSold'] - test_df['YearBuilt']

# Remodelage
train_df['RemodelAge'] = train_df['YrSold'] - train_df['YearRemodAdd']
test_df['RemodelAge'] = test_df['YrSold'] - test_df['YearRemodAdd']

# TotalPorchSF
train_df['TotalPorchSF'] = train_df['OpenPorchSF'] + train_df['EnclosedPorch'] + train_df['3SsnPorch'] + train_df['ScreenPorch'] + train_df['WoodDeckSF']
test_df['TotalPorchSF'] = test_df['OpenPorchSF'] + test_df['EnclosedPorch'] + test_df['3SsnPorch'] + test_df['ScreenPorch'] + test_df['WoodDeckSF']

# TotalBath
train_df['TotalBath'] = train_df['FullBath'] + (train_df['HalfBath'] * 0.5) + train_df['BsmtFullBath'] + (train_df['BsmtHalfBath'] * 0.5)
test_df['TotalBath'] = test_df['FullBath'] + (test_df['HalfBath'] * 0.5) + test_df['BsmtFullBath'] + (test_df['BsmtHalfBath'] * 0.5)

# TotalArea
train_df['TotalArea'] = train_df['GrLivArea'] + train_df['TotalBsmtSF']
test_df['TotalArea'] = test_df['GrLivArea'] + test_df['TotalBsmtSF']

# Dropping unnecessary columns
train_df = train_df.drop(columns=['Id', 'YearBuilt', 'YearRemodAdd', 'GarageArea','BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 
                                  '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'TotalBsmtSF','FullBath', 
                                  'HalfBath', 'BsmtFullBath', 'BsmtHalfBath'])
test_df = test_df.drop(columns=['YearBuilt', 'YearRemodAdd', 'GarageArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 
                                '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'TotalBsmtSF', 'FullBath', 
                                'HalfBath', 'BsmtFullBath', 'BsmtHalfBath']) 


correlation_matrix = train_df.corr(numeric_only=True)
plt.figure(figsize=(20, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Matrix')
# plt.show()
plt.close()

sns.histplot(train_df['SalePrice'], bins=40, kde=True)
plt.title('SalePrice Distribution')
plt.xlabel('SalePrice')
plt.ylabel('Frequency')
# plt.show()
plt.close()

# Log transformation of SalePrice to reduce skewness
train_df['SalePrice'] = np.log1p(train_df['SalePrice'])
sns.histplot(train_df['SalePrice'], bins=40, kde=True)
plt.title('Log(SalePrice) Distribution')
plt.xlabel('Log(SalePrice)')
plt.ylabel('Frequency')
# plt.show()
plt.close()

print(train_df.dtypes[train_df.dtypes == 'object'])
# print(train_df.dtypes[train_df.dtypes != 'object'])
# Converting categorical variables to ordinal and one-hot encoded variables
ord_cols = ['LotShape', 'LandContour', 'Utilities', 'LandSlope', 'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'BsmtExposure',
             'BsmtFinType1', 'HeatingQC', 'CentralAir', 'KitchenQual', 'Functional', 'FireplaceQu', 'GarageFinish',
              'GarageQual', 'PavedDrive']
ohe_cols = ['MSZoning', 'Street', 'LotConfig', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle', 'RoofStyle', 
            'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'Foundation', 'Heating', 'Electrical', 'GarageType', 'SaleType', 'SaleCondition']

# Creating a list of numerical columns
num_cols = train_df.select_dtypes(include = ['int64', 'float64']).columns.tolist()
num_cols.remove('SalePrice')

# Creating a pipeline for numerical features
num_pipe = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')), 
    ('scaler', StandardScaler())    
])

# Creating a pipeline for ordinal features
ord_pipe = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])
# Creating a pipeline for one-hot encoded features
ohe_pipe = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Creating a column transformer to apply the pipelines to the respective columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipe, num_cols),
        ('ord', ord_pipe, ord_cols),
        ('ohe', ohe_pipe, ohe_cols)
    ],
    remainder='passthrough',
    n_jobs=-1
)

pipe = Pipeline(steps=[
    ('preprocessor', preprocessor)
])
# Splitting the data into training and testing sets
X = train_df.drop(columns=['SalePrice'])
y = train_df['SalePrice']
X_prepared = pipe.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_prepared, y, test_size=0.2, random_state=42)

# Creating a linear regression model
lr = LinearRegression()
# Fitting the model
lr.fit(X_train, y_train)
# Making predictions
y_pred_lr = lr.predict(X_test)
# Calculating the mean squared error
mse_lr = mean_squared_error(y_test, y_pred_lr)
print(f'Linear Regression MSE: {mse_lr}')

# Creating a Ridge regression model
ridge = Ridge()
# Performing grid search for hyperparameter tuning
param_grid_ridge = {
    'alpha': [0.01, 0.1, 1.0, 10, 100],
    'fit_intercept': [True],
    'solver': ['auto', 'saga', 'lsqr']
}
grid_search_ridge = GridSearchCV(estimator=ridge, param_grid=param_grid_ridge, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_ridge.fit(X_train, y_train)
rmse_ridge = np.sqrt(-1 * grid_search_ridge.best_score_)
print(f'Ridge Regression RMSE: {rmse_ridge}')

# Creating a Random Forest Regressor model
rf = RandomForestRegressor(random_state=42)
param_grid = {
    'n_estimators': [100, 250, 500],
    'max_depth': [5, 10, 15],
    'min_samples_split': [3, 5, 10],
}
# Performing grid search for hyperparameter tuning
grid_search_rf = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_rf.fit(X_train, y_train)
rmse_rf = np.sqrt(-1 * grid_search_rf.best_score_)
print(f'Random Forest RMSE: {rmse_rf}')

# Creating an XGBoost Regressor model
xgb = XGBRegressor(random_state=42)
param_grid_xgb = {
    'n_estimators': [500],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3],
    'min_child_weight': [1, 2, 3],
    'gamma': [0, 0.1, 0.2],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
}
# Performing grid search for hyperparameter tuning
grid_search_xgb = GridSearchCV(estimator=xgb, param_grid=param_grid_xgb, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_xgb.fit(X_train, y_train)
rmse = np.sqrt(-1 * grid_search_xgb.best_score_)
print(f'XGBoost RMSE: {rmse}')

# Creating a Gradient Boosting Regressor model 
gbr = GradientBoostingRegressor(random_state=42)
param_grid_gbr = {
    'n_estimators': [100, 250, 500],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10]
}
# Performing grid search for hyperparameter tuning
grid_search_gbr = GridSearchCV(estimator=gbr, param_grid=param_grid_gbr, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_gbr.fit(X_train, y_train)
rmse_gbr = np.sqrt(-1 * grid_search_gbr.best_score_)
print(f'Gradient Boosting RMSE: {rmse_gbr}')

# Creating a LGBM Regressor model
lgbm = lgbm.LGBMRegressor(random_state= 42)
param_grid_lgbm = {
    'boosting_type': ['gbdt', 'dart'],
    'num_leaves': [20, 30, 40],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, -1],
    'min_child_samples': [5, 10, 20]
}
# Performing grid search for hyperparameter tuning
grid_search_lgbm = GridSearchCV(estimator = lgbm, param_grid= param_grid_lgbm, cv=3, scoring= 'neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_lgbm.fit(X_train, y_train)
rmse_lgbm = np.sqrt(-1 * grid_search_lgbm.best_score_)
print(f'LGBM RMSE: {rmse_lgbm}')

# Creating a CatBoost Regressor model
catb= CatBoostRegressor(loss_function= 'RMSE')
param_grid_catb = {
        'iterations': [100, 500, 1000],
        'depth' : [4, 6, 8, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.5]
}
# Performing grid search for hyperparameter tuning
grid_search_catb = GridSearchCV(estimator= catb, param_grid = param_grid_catb, cv =3 , scoring= 'neg_mean_squared_error',n_jobs=-1, verbose=False)
grid_search_catb.fit(X_train, y_train)
rmse_catb = np.sqrt(-1* grid_search_catb.best_score_)
print(f'Catboost RMSE: {rmse_catb}')

# Creating a Voting Regressor model
vr = VotingRegressor([('gbr', grid_search_gbr.best_estimator_),
                     ('xgb', grid_search_xgb.best_estimator_),
                     ('ridge', grid_search_ridge.best_estimator_)],
                     weights=[2,3,1])

vr.fit(X_train, y_train)
y_pred_vr = vr.predict(X_test)
# Calculating the mean squared error for LGBM
mse_vr = mean_squared_error(y_test, y_pred_vr)
print(f'Voting Regressor MSE: {mse_vr}')
rmse_vr = root_mean_squared_error(y_test, y_pred_vr)
print(f'Voting Regressor RMSE:  {rmse_vr}')

estimators = [('rf', grid_search_rf.best_estimator_),
              ('gbr', grid_search_gbr.best_estimator_),
              ('xgb', grid_search_xgb.best_estimator_),
              ('lgbm', grid_search_lgbm.best_estimator_),
              ('cat', grid_search_catb.best_estimator_)]

stack = StackingRegressor(estimators= estimators, final_estimator=vr)
stack.fit(X_train,y_train)
y_pred_stack = stack.predict(X_test)
rmse_stack = root_mean_squared_error(y_test, y_pred_stack)
print(f'Stacking Regressor rmse: {rmse_stack}')

df_test_preprocess = pipe.transform(test_df)

y_stack = np.exp(stack.predict(df_test_preprocess))
df_y_stack_out = test_df[['Id']]
df_y_stack_out['SalePrice'] = y_stack
df_y_stack_out.to_csv('predicted_house_prices.csv', index=False)