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

# Извлекаем актуальные показатели из результатов расчётов для итогового отчёта:
event_seg = retention_data['by_event_type']
device_seg = retention_data['by_device']
region_seg = retention_data['by_region']

top_event = event_seg.index[0]
top_event_share = event_seg.iloc[0]['users_share_pct']

mobile_share = device_seg.loc['mobile', 'users_share_pct']
mobile_ret = device_seg.loc['mobile', 'return_rate_pct']
desktop_ret = device_seg.loc['desktop', 'return_rate_pct']

top_region = region_seg.index[0]
top_region_share = region_seg.iloc[0]['users_share_pct']

hyp1 = retention_data['hypotheses']['sport_vs_concerts']
hyp2 = retention_data['hypotheses']['top_regions_vs_others']

hyp1_status = 'подтвердилась' if hyp1['confirmed'] else 'не подтвердилась'
hyp2_status = 'подтвердилась' if hyp2['confirmed'] else 'не подтвердилась'

top_corr_feature = corr_data['corr_orders_segment'].index[0]
top_corr_val = round(corr_data['corr_orders_segment'].iloc[0]['orders_segment'], 2)


# 5. Выводим итоговый отчёт в терминал:
print('\n--- ИТОГОВЫЙ ОТЧЁТ ПО ПРОЕКТУ ---')
print(f"Общая доля вернувшихся пользователей (2+ заказа): {retention_data['overall_return_rate_pct']}%")

print('\nТоп сегментов по типу первого мероприятия:')
print(event_seg)

print('\nРаспределение и возвраты по устройствам:')
print(device_seg)

print('\nТоп-10 регионов по числу пользователей:')
print(region_seg.head(10))

print('\nКорреляция признаков с сегментами заказов (phi_k):')
print(corr_data['corr_orders_segment'])

print('\nКлючевые выводы:')
print(
    f'1. Основные точки входа: категория «{top_event}» ({top_event_share}%), '
    f'мобильные устройства ({mobile_share}%) и {top_region} ({top_region_share}%).'
)
print(
    f'2. Пользователи mobile возвращаются с долей {mobile_ret}%, '
    f'тогда как на desktop доля возвратов составляет {desktop_ret}%.'
)
print(
    f"3. Гипотеза 1 (Спорт vs Концерты) {hyp1_status}: "
    f"доля возвратов в спорте — {hyp1['sport_return_rate_pct']}%, "
    f"в концертах — {hyp1['concerts_return_rate_pct']}%."
)
print(
    f"4. Гипотеза 2 (Крупные регионы vs остальные) {hyp2_status}: "
    f"средний возврат в топ-2 регионах ({', '.join(hyp2['top2_regions'])}) — "
    f"{hyp2['top2_mean_return_pct']}%, в остальных регионах из топ-10 — "
    f"{hyp2['other_top_mean_return_pct']}%."
)
print(
    f'5. Наиболее сильную связь с сегментом числа заказов показывает признак '
    f'«{top_corr_feature}» (phi_k = {top_corr_val}), а стартовые параметры первого заказа влияют слабо.'
)

    