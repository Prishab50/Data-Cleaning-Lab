# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Dataset 1: College Completion Data

# Step 1:
# Question being Addressed: Can we predict a college's graduation rate of high (50%>) or low (<50%)?

# Step 2:
# Individual Business Metric: College/University Graduation Rate

# %%
# Load data
college = pd.read_csv('cc_institution_details.csv')

# %%
# Convert categorical columns
cols = ['level', 'control', 'basic']
college[cols] = college[cols].astype('category')

# %%
# Handle Missing Values
missing_cols = college.isna().sum()
drop_cols = missing_cols[missing_cols > len(college) * 0.25].index
college = college.drop(columns=drop_cols)

# %%
# Secondary Drop (Remove unneeded features)
drop_cols_2 = [
    'index', 'chronname', 'unitid', 'site', 'grad_150_value',
    'grad_150_percentile', 'city', 'similar', 'long_x',
    'lat_y', 'state_sector_ct', 'carnegie_ct', 'counted_pct', 'state'
]
college = college.drop(columns=drop_cols_2, errors='ignore')

# %%
# Simplify 'basic' column categories
def college_type(name):
    name_str = str(name).lower()
    if 'school' in name_str:
        return 'Specialized'
    elif 'associates' in name_str:
        return 'Associates'
    elif 'baccalaureate' in name_str:
        return 'Baccalaureate'
    elif 'research' in name_str:
        return 'Research'
    else:
        return 'Other'


college['basic'] = college['basic'].apply(college_type)
college = college.dropna()

# %%
# Create Target Class
bins = [0, 50, 100]
labels = ['Low', 'High']
college['grad_category'] = pd.cut(
    college['grad_100_value'], bins=bins, labels=labels
)

# %%
# One-Hot Encoding and Scaling
college_encoded = pd.get_dummies(college, columns=cols)
college_encoded['grad_category'] = college_encoded['grad_category'].map(
    {'Low': 0, 'High': 1}
).astype(float)

# %%
# Scale numeric features (excluding the target)
numeric_cols = list(college_encoded.select_dtypes('number').columns)
numeric_cols.remove('grad_category')

scaler = MinMaxScaler()
college_encoded[numeric_cols] = scaler.fit_transform(
    college_encoded[numeric_cols]
)

# %%
# Prevalence Calculation
prevalence = round(college_encoded['grad_category'].mean() * 100, 2)
print(f'The prevalence of high (>=50%) graduation rates is {prevalence}%.\n')

# %%
# Split Data
# Dropping the continuous target variables
college_clean = college_encoded.drop(
    columns=['grad_100_value', 'grad_100_percentile'], errors='ignore'
)
college_clean = college_clean.dropna(subset=['grad_category'])

train, test = train_test_split(
    college_clean,
    train_size=0.6,
    stratify=college_clean['grad_category'],
)

print(f"Training set shape: {train.shape}")
print(f"Test set shape: {test.shape}")

# %%
# Splitting remaining data into tuning and testing
tune, test = train_test_split(
    college_clean,
    train_size=.4,
    stratify=college_clean['grad_category'],
)

# %%
# Verify prevalence in training set
print("Training set class distribution:")
print(train['grad_category'].value_counts())
train_prevalence = train['grad_category'].mean()
print(f"Training prevalence: {train_prevalence:.2%}")

# %%
# Verify prevalence in tuning set
print("\nTuning set class distribution:")
print(tune['grad_category'].value_counts())
tune_prevalence = tune['grad_category'].mean()
print(f"Tuning prevalence: {tune_prevalence:.2%}")

# %%
# Verify prevalence in test set
print("\nTest set class distribution:")
print(test['grad_category'].value_counts())
test_prevalence = test['grad_category'].mean()
print(f"Test prevalence: {test_prevalence:.2%}")

# Step 3:
# The dataset contains a lot of information about the college that can help
# us figure out if it has a high or low graduation rate, but it also lacks data
# on individual students that attend the schools. I feel that the dataset is
# robust enough to help predict low-performing and high-performing schools;
# however, the lack of student demographic data may cause it to not be as
# accurate as it could.

# Dataset 2: Job Placement Data

# Step 1:
# Question being Addressed: Will a student recieve a high (top 50% of students)
# salary based on their academic performance and work experience?

# Step 2:
# Business Metric: Student Starting Salary

# %%
placement = pd.read_csv('placement_data.csv')

# %%
# Dropping unneeded columns
col_drop = ['sl_no', 'gender', 'ssc_b', 'hsc_b', 'etest_p']
placement = placement.drop(columns=col_drop)

# %%
# Dropping data with people who were not placed in a job
placement = placement[placement['status'] == 'Placed']

# %%
# Removing status
placement = placement.drop('status', axis=1)

# %%
# Check for missing values
placement.isna().sum()

# %%
# Convert categorical data
cat_col = ['hsc_s', 'degree_t', 'workex', 'specialisation']
placement[cat_col] = placement[cat_col].astype('category')

# %%
# Creating target variable
median_salary = placement['salary'].median()
placement['salary_category'] = (
    placement['salary'] >= median_salary
).astype(float)

# %%
# Calculating prevalence
prevalence = placement['salary_category'].mean()
print(f"Prevalence of high-salary placements: {prevalence:.2%}")

# %%
# Encoding categorical data
placement_encoded = pd.get_dummies(placement, columns=cat_col)

# %%
# Scaling the numerical columns
num_cols = ['degree_p', 'mba_p', 'ssc_p', 'hsc_p']
scaler = MinMaxScaler()
placement_encoded[num_cols] = scaler.fit_transform(placement_encoded[num_cols])

# %%
# Training and testing
placement_clean = placement_encoded.drop(columns=['salary'])

train, test = train_test_split(
    placement_clean,
    train_size=0.7,
    stratify=placement_clean['salary_category'],
)

# %%
# Verify prevalence in training set
print("Training set class distribution:")
print(train['salary_category'].value_counts())
train_prevalence = train['salary_category'].mean()
print(f"Training prevalence: {train_prevalence:.2%}")

# %%
# Splitting remaining data into tuning and testing
tune, test = train_test_split(
    placement_clean,
    train_size=.3,
    stratify=placement_clean['salary_category'],
)

# %%

# Verify prevalence in tuning set
print("\nTuning set class distribution:")
print(tune['salary_category'].value_counts())
tune_prevalence = tune['salary_category'].mean()
print(f"Tuning prevalence: {tune_prevalence:.2%}")

# Verify prevalence in test set
print("\nTest set class distribution:")
print(test['salary_category'].value_counts())
test_prevalence = test['salary_category'].mean()
print(f"Test prevalence: {test_prevalence:.2%}")

# %%
# Step 3:
# I feel that work experience will be the strongest predictor of a salary
# a student will recieve rather than educational features. Also, having
# removed the students who were not placed, the dataset is much smaller
# which raises some concerns that the model will be an overfit or may not
# be able to find common patterns among the students.