import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
import phik

load_dotenv()

class DataProcessor:
    def __init__(self, rates_path:str = 'https://code.s3.yandex.net/datasets/final_tickets_tenge_df.csv') -> None:
        self.rates_path = rates_path
        self.rates_df: pd.DataFrame | None = None

    # загрузка данных
    def load_data(self):
        db_user = os.getenv('DB_USER')
        db_pwd = os.getenv('DB_PWD')  
        db_host = os.getenv('DB_HOST')
        db_port = os.getenv('DB_PORT')
        db_name = os.getenv('DB_NAME')

        connection_string = f'postgresql://{db_user}:{db_pwd}@{db_host}:{db_port}/{db_name}'
        engine = create_engine(connection_string) 

        query = '''
        SELECT
            p.user_id,
            p.device_type_canonical,
            p.order_id,
            p.created_dt_msk AS order_dt,
            p.created_ts_msk AS order_ts,
            p.currency_code,
            p.revenue,
            p.tickets_count,
            (p.created_dt_msk::date - LAG(p.created_dt_msk::date) OVER (
                PARTITION BY p.user_id 
                ORDER BY p.created_dt_msk
            ))::int AS days_since_prev,
            p.event_id,
            e.event_name_code AS event_name,
            e.event_type_main,
            p.service_name,
            r.region_name,
            c.city_name
        FROM afisha.purchases AS p
        LEFT JOIN afisha.events AS e ON p.event_id = e.event_id
        LEFT JOIN afisha.city AS c ON e.city_id = c.city_id
        LEFT JOIN afisha.regions AS r ON c.region_id = r.region_id
        WHERE p.device_type_canonical IN ('mobile', 'desktop')
        AND e.event_type_main != 'фильм'
        ORDER BY p.user_id;
        ''' 
        self.df = pd.read_sql_query(query, con=engine)
        return self.df
    
    # загрузка файла с курсами валют
    def load_currency_rates(self) -> pd.DataFrame:
        self.rates_df = pd.read_csv(self.rates_path)
        return self.rates_df
    
    # предобработка данных
    def preprocess(self) -> pd.DataFrame:
        if self.df is None:
            self.load_data()
        if self.rates_df is None:
            self.load_currency_rates()
        
        df = self.df
        tenge_df = self.rates_df

        # приведение типов дат и объединение с курсами валют
        tenge_df['data'] = pd.to_datetime(tenge_df['data'])
        df = df.merge(tenge_df[['data', 'curs']],left_on='order_dt', right_on='data', how='left') 
        df['revenue_rub'] = df.apply(
            lambda row: row['revenue'] if row['currency_code'] == 'rub' else round(row['revenue'] * row['curs'] / 100, 2),
            axis = 1
        )
        df = df.drop(columns=['data', 'curs'])

        # оптимизация целочисленных типов
        df['tickets_count'] = pd.to_numeric(df['tickets_count'], downcast='integer')
        df['days_since_prev'] = df['days_since_prev'].astype('Int32')

        # удаление неявных дубликатов
        subset_cols = [
            'user_id',
            'order_ts',
            'device_type_canonical',
            'service_name',
            'event_id',
            'revenue'
        ]
        df = df.drop_duplicates(subset=subset_cols, keep='first').reset_index(drop=True)

        # фильтрация нулевой/отрицательной выручки и выбросов выше 99-го перцентиля
        df = df[df['revenue_rub'] > 0].copy()
        p99_revenue = df['revenue_rub'].quantile(0.99)
        df = df[df['revenue_rub'] <= p99_revenue].reset_index(drop=True)

        self.df = df
        return self.df
    
    






