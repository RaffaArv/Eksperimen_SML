import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler

def run_preprocessing(input_path, output_dir):
    print("Memulai proses otomatisasi preprocessing data...")
    
    # 1. Load Data
    df = pd.read_csv(input_path)
    
    # 2. Hapus kolom yang tidak relevan
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        
    # 3. Handle tipe data error dan missing value
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        
    # 4. Encoding Data Kategorikal
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
        
    # 5. Split Fitur dan Target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # 6. Standarisasi
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # 7. Gabungkan Data
    df_cleaned = pd.concat([X_scaled_df, y.reset_index(drop=True)], axis=1)
    
    # 8. Simpan File
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'cleaned_telco_auto.csv')
    df_cleaned.to_csv(output_path, index=False)
    
    print(f"Selesai! Data bersih otomatis tersimpan di: {output_path}")
    return df_cleaned

if __name__ == "__main__":
    # Karena script ini ada di dalam folder 'preprocessing', 
    # kita arahkan input path mundur satu folder ('../') ke tempat file mentah berada
    input_file = 'D:\Pijak\Submission\Eksperimen_SML_Raffa\Telco_churn.csv'
    output_folder = 'Telcochurn_preprocessing'
    
    run_preprocessing(input_file, output_folder)