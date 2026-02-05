import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import MinMaxScaler

# cleaning and filtering job placement dataset
def clean_placement_data(df):
    # filter for only placed students
    df = df[df['status'] == 'Placed'].copy()
    
    # drop uneeded columns
    col_drop = ['sl_no', 'gender', 'ssc_b', 'hsc_b', 'etest_p']
    df = df.drop(columns=col_drop, errors='ignore')
    
    # define categorical vs numerical types
    cat_cols = ['hsc_s', 'degree_t', 'workex', 'specialisation']
    df[cat_cols] = df[cat_cols].astype('category')
    
    return df

# create target
def create_salary_target(df):
    median = df['salary'].median()
    df['salary_category'] = (df['salary'] >= median).astype(float)
    
    # Remove raw salary and status 
    df = df.drop(columns=['salary', 'status'], errors='ignore')
    return df

# scaling and encoding
def prepare_placement(df, categorical_cols, numeric_cols):
    # One-Hot Encoding
    df_encoded = pd.get_dummies(df, columns=categorical_cols)
    
    # Scaling
    scaler = MinMaxScaler()
    df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])
    
    return df_encoded

# splitting data for train, test, and tune
def split_placement(df, split_p):
    # Split off Test set (p%)
    train_tune, test = train_test_split(
        df, 
        train_size=split_p, 
        stratify=df['salary_category']
    )
    
    tune, test = train_test_split(
        df, 
        train_size=1-split_p, 
        stratify=df['salary_category'],
    )
    return train_tune, tune, test



# initial cleaning
def clean_college_data(df):
    # convert categorical data
    cols = ['level', 'control', 'basic']
    df[cols] = df[cols].astype('category')
    
    # drop columns with > 25% missing data
    missing_cols = df.isna().sum()
    drop_cols = missing_cols[missing_cols > len(df) * 0.25].index
    df = df.drop(columns=drop_cols)
    
    # secondary drop of unneeded features
    drop_cols_2 = ['index', 'chronname', 'unitid', 'site', 'grad_150_value', 
                   'grad_150_percentile', 'city', 'similar', 'long_x', 
                   'lat_y', 'state_sector_ct', 'carnegie_ct', 'counted_pct', 'state']
    df = df.drop(columns=drop_cols_2, errors='ignore')
    
    # simplify the 'basic' column
    def simplify_type(name):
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
        
    df['basic'] = df['basic'].apply(simplify_type)
    return df.dropna()

# create target
def create_grad_target(df):
    bins = [0, 50, 100]
    labels = ['Low', 'High']
    df['grad_category'] = pd.cut(df['grad_100_value'], bins=bins, labels=labels)
    
    # Map to numeric and drop related continuous features 
    df['grad_category'] = df['grad_category'].map({'Low': 0, 'High': 1}).astype(float)
    df = df.drop(columns=['grad_100_value', 'grad_100_percentile'], errors='ignore')
    
    # Final check for target NaNs
    return df.dropna(subset=['grad_category'])

# encoding and scaling
def prepare_college_data(df):
    # One-hot encode categorical features
    df_encoded = pd.get_dummies(df, columns=['level', 'control', 'basic'])
    
    # identify numeric columns for scaling (without target)
    num_cols = list(df_encoded.select_dtypes('number').columns)
    if 'grad_category' in num_cols:
        num_cols.remove('grad_category')
    
    scaler = MinMaxScaler()
    df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])
    return df_encoded

# splitting into train, test, and tuen
def split_college(df, split_p):
    # Create the initial split (p% training)
    train_tune, test = train_test_split(
        df, 
        train_size=split_p, 
        stratify=df['grad_category'],
    )
    # Split the remaining into tune and test
    tune, test = train_test_split(
        df, train_size=1-split_p, 
        stratify=df['grad_category'],
    )
    return train_tune, tune, test


print(f'Testing job placement dataset pipeline: ')

placement_raw = pd.read_csv('placement_data.csv')

# test pipeline
p_step1 = clean_placement_data(placement_raw)     
p_step2 = create_salary_target(p_step1)           
p_step3 = prepare_placement(p_step2, ['hsc_s', 'degree_t', 'workex', 'specialisation'], ['degree_p', 'mba_p', 'ssc_p', 'hsc_p'])        
p_train, p_tune, p_test = split_placement(p_step3, 0.5)


# verification
print(f"Train: {p_train.shape}, Tune: {p_tune.shape}, Test: {p_test.shape}")
print(f"Target Prevalence: {p_train['salary_category'].mean():.2%}")




print('Testing college dataset pipeline:')
college_raw = pd.read_csv('cc_institution_details.csv')

c_step1 = clean_college_data(college_raw)
c_step2 = create_grad_target(c_step1)
c_step3 = prepare_college_data(c_step2)
c_train, c_tune, c_test = split_college(c_step3, 0.5)

# verification
print(f"College Dataset Pipeline Complete.")
print(f"Train: {c_train.shape}, Tune: {c_tune.shape}, Test: {c_test.shape}")
print(f"Target Prevalence: {c_train['grad_category'].mean():.2%}")