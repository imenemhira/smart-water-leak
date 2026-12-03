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
logger.info('Saving the splits')

output_path_X_train = Path('data/splits/X_train.csv')
output_path_X_train.parent.mkdir(parents=True, exist_ok=True)
X_train.to_csv(output_path_X_train, index=False)

output_path_y_train = Path('data/splits/y_train.csv')
y_train.to_csv(output_path_y_train, index=False)

output_path_X_val = Path('data/splits/X_val.csv')
X_val.to_csv(output_path_X_val, index=False)

output_path_y_val = Path('data/splits/y_val.csv')
y_val.to_csv(output_path_y_val, index=False)

output_path_X_test = Path('data/splits/X_test.csv')
X_test.to_csv(output_path_X_test, index=False)

output_path_y_test = Path('data/splits/y_test.csv')
y_test.to_csv(output_path_y_test, index=False)

logger.info('All splits saved successfully')
