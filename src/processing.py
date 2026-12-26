import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
import phik

load_dotenv()

class DataProcessor:
    def __init__(self, rates_path:str = 'https://code.s3.yandex.net/datasets/final_tickets_tenge_df.csv') -> None:
        self.rates_path = rates_path
        self.df = None
        self.rates_df = None
        self.user_profile = None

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
    
    def create_user_profiles(self) -> pd.DataFrame:
        if self.df is None:
            self.preprocess()

        df = self.df.sort_values(by='order_ts').reset_index(drop=True)
        user_profile = df.groupby('user_id', as_index=False).agg(
            first_order_dt=('order_dt', 'first'),               # Дата первого заказа
            last_order_dt=('order_dt', 'last'),                 # Дата последнего заказа
            first_device=('device_type_canonical', 'first'),    # Устройство первого заказа
            first_region=('region_name', 'first'),              # Регион первого заказа
            first_event_type=('event_type_main', 'first'),      # Жанр первого мероприятия
            orders_count=('order_id', 'count'),                 # Общее количество заказов
            avg_revenue_rub=('revenue_rub', 'mean'),            # Средняя выручка с одного заказа (руб.)
            avg_days_between=('days_since_prev', 'mean')        # Среднее время между заказами (дней)
        )
        user_profile['is_two'] = (user_profile['orders_count'] >= 2).astype(int)

        user_profile['first_order_dt'] = pd.to_datetime(user_profile['first_order_dt'])
        days_map = {
            0: 'Понедельник',
            1: 'Вторник',
            2: 'Среда',
            3: 'Четверг',
            4: 'Пятница',
            5: 'Суббота',
            6: 'Воскресенье'
        }

        user_profile['first_order_dow_num'] = user_profile['first_order_dt'].dt.dayofweek
        user_profile['first_order_dow'] = user_profile['first_order_dow_num'].map(days_map)

        # Фильтрация пользователей с аномальным количеством заказов (выше 99-го перцентиля)
        p99_orders = user_profile['orders_count'].quantile(0.99)
        user_profile = user_profile[user_profile['orders_count'] <= p99_orders].reset_index(drop=True)

        self.user_profile = user_profile
        return self.user_profile
    
    def calculate_retention_and_hypotheses(self) -> dict:
        if self.user_profile is None:
            self.create_user_profiles()

        df_prof = self.user_profile
        overall_return_rate = round(df_prof['is_two'].mean() * 100, 2)

        # Функция для расчёта количества пользователей, доли от выборки и доли возвратов по признаку
        def analyze_segment(col_name):
            seg = df_prof.groupby(col_name, as_index = False).agg(
                users_cnt=('user_id', 'count'),         # Количество пользователей в сегменте
                return_rate=('is_two', 'mean')          # Доля вернувшихся (is_two)
            )

            # Считаем долю сегмента в общей выборке (%) и переводим долю возвратов в %
            seg['users_share_pct'] = (seg['users_cnt'] / len(df_prof) * 100).round(2)
            seg['return_rate_pct'] = (seg['return_rate'] * 100).round(2)
            
            # Сортируем по убыванию числа пользователей
            seg = seg[['users_cnt', 'users_share_pct', 'return_rate_pct']].set_index(seg[col_name])
            return seg.sort_values(by='users_cnt', ascending=False)
        
        event_seg = analyze_segment('first_event_type')
        device_seg = analyze_segment('first_device')
        region_seg = analyze_segment('first_region')

        # Проверка Гипотезы 1: возвраты в сегменте 'спорт' выше, чем в 'концертах'
        sport_rate = event_seg.loc['спорт', 'return_rate_pct'] if 'спорт' in event_seg.index else None
        concert_rate = event_seg.loc['концерты', 'return_rate_pct'] if 'концерты' in event_seg.index else None

        if sport_rate is not None and concert_rate is not None:
            hyp1_confirmed = bool(sport_rate > concert_rate)
        else:
            hyp1_confirmed = False

        # Проверка Гипотезы 2: в крупнейших регионах (топ-2 по числу пользователей)
        # доля возвратов выше, чем в остальных менее массовых регионах (остальные из топ-10)
        top2_regions = region_seg.head(2)
        other_top_regions = region_seg.iloc[2:10]

        top2_mean_return = round(top2_regions['return_rate_pct'].mean(), 2)
        other_mean_return = round(other_top_regions['return_rate_pct'].mean(), 2)
        hyp2_confirmed = bool(top2_mean_return > other_mean_return)

        hypotheses_summary = {
            'sport_vs_concerts': {
                'sport_return_rate_pct': sport_rate,
                'concerts_return_rate_pct': concert_rate,
                'confirmed': hyp1_confirmed,
            },
            'top_regions_vs_others': {
                'top2_regions': list(top2_regions.index),
                'top2_mean_return_pct': top2_mean_return,
                'other_top_mean_return_pct': other_mean_return,
                'top10_regions_table': region_seg.head(10),
                'confirmed': hyp2_confirmed,
            },
        }

        return {
            'overall_return_rate_pct': overall_return_rate,
            'by_event_type': event_seg,
            'by_device': device_seg,
            'by_region': region_seg,
            'hypotheses': hypotheses_summary,
        }
    
    def run_correlation_analysis(self) -> dict:
        if self.user_profile is None:
            self.create_user_profiles()

        df_phik = self.user_profile.copy()
        df_phik['orders_count'] = df_phik['orders_count'].astype(int)
        df_phik['avg_revenue_rub'] = df_phik['avg_revenue_rub'].astype(float)
        df_phik['avg_days_between'] = df_phik['avg_days_between'].astype(float)

        cols_raw = [
            'first_device', 'first_region', 'first_event_type',
            'first_order_dow', 'avg_revenue_rub', 'avg_days_between', 'orders_count'
        ]
        interval_cols_raw = ['avg_revenue_rub', 'avg_days_between', 'orders_count']

        correlation_matrix_raw = df_phik[cols_raw].phik_matrix(interval_cols=interval_cols_raw)
        corr_orders_count = (
            correlation_matrix_raw.loc[correlation_matrix_raw.index != 'orders_count'][['orders_count']]
            .sort_values(by='orders_count', ascending=False)
        )

        def segment_orders(n):
            if n == 1:
                return '1 заказ'
            elif n == 2:
                return '2 заказа'
            elif 3 <= n <= 4:
                return '3-4 заказа'
            else:
                return '5 и более заказов'

        df_phik['orders_segment'] = df_phik['orders_count'].apply(segment_orders)

        cols_seg = [
            'first_device', 'first_region', 'first_event_type',
            'first_order_dow', 'avg_revenue_rub', 'avg_days_between', 'orders_segment'
        ]
        interval_cols_seg = ['avg_revenue_rub', 'avg_days_between']

        correlation_matrix_seg = df_phik[cols_seg].phik_matrix(interval_cols=interval_cols_seg)
        corr_orders_segment = (
            correlation_matrix_seg.loc[correlation_matrix_seg.index != 'orders_segment'][['orders_segment']]
            .sort_values(by='orders_segment', ascending=False))
        
        segment_stats = (
            df_phik.groupby('orders_segment')[['avg_days_between', 'avg_revenue_rub']]
            .agg(['count', 'mean', 'median'])
            .round(2)
        )

        return {
            'corr_orders_count': corr_orders_count,
            'corr_orders_segment': corr_orders_segment,
            'segment_stats': segment_stats,
            'df_with_segments': df_phik,
        }








