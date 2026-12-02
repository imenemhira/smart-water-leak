import pandas as pd
from src.data.ingestion import get_data
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger=logging.getLogger(__name__)

file_path=Path('data/raw/dataset.csv')
df=get_data(file_path)

def preprocessing(df: pd.DataFrame)-> pd.DataFrame :
    df=df.drop_duplicates()
    logger.info(' duplicates deleted')
    x=df.drop(columns=['Leak'])
    y=df['Leak']
    logger.info(' data seperated')
    return df,x ,y
df,x, y = preprocessing(df)
output_path=Path('data/processed/cleaned_data.csv')
output_path.parent.mkdir(parents=True,exist_ok=True)
df.to_csv(output_path,index=False)
logger.info('cleaned dataset saved successfully')
X_train, X_temp, y_train, y_temp = train_test_split(
    x, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)  
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
logger.info('dataset scaled')