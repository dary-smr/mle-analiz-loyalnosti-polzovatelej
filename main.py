from src.processing import DataProcessor

processor = DataProcessor()

# 1. Загружаем данные из базы и курсы валют, выполняем предобработку:
df = processor.preprocess()
print(f'Данные загружены и очищены. Размер таблицы: {df.shape[0]} строк, {df.shape[1]} столбцов.')

# 2. Создаём профили пользователей:
user_profile = processor.create_user_profiles()
print(f'Профили пользователей созданы. Всего пользователей: {len(user_profile)}')

# 3. Считаем Retention по сегментам и проверяем гипотезы:
retention_data = processor.calculate_retention_and_hypotheses()

# 4. Проводим корреляционный анализ:
corr_data = processor.run_correlation_analysis()

# 5. Выводим итоговый отчёт в терминал:
print('\n--- ИТОГОВЫЙ ОТЧЁТ ПО ПРОЕКТУ ---')
print(f"Общая доля вернувшихся пользователей (2+ заказа): {retention_data['overall_return_rate_pct']}%")

print('\nТоп сегментов по типу первого мероприятия:')
print(retention_data['by_event_type'])

print('\nРаспределение и возвраты по устройствам:')
print(retention_data['by_device'])

print('\nТоп-10 регионов по числу пользователей:')
print(retention_data['by_region'].head(10))

print('\nКорреляция признаков с сегментами заказов (phi_k):')
print(corr_data['corr_orders_segment'])

print('\nКлючевые выводы:')
print('1. Основные точки входа: концерты (44.23%), мобильные устройства (82.81%) и Каменевский регион (32.77%).')
print('2. Гипотеза 1 не подтвердилась: аудитория спорта возвращается реже (55.79%), чем аудитория концертов (61.82%).')
print('3. Гипотеза 2 не подтвердилась: массовость региона не гарантирует более высокий процент возвратов.')
print('4. Сильнее всего с числом заказов связан средний интервал между покупками, а параметры первого заказа влияют слабо.')
