import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

df_ctd = pd.read_excel(r"SkiveFjord-NOVANA-ctd-2000-2025.xlsx")
df_wq = pd.read_excel(r"SkiveFjord-NOVANA-wq-2000-2025.xlsx")

df_m_b_ctd = pd.read_csv(r"MIKE_SkiveFjord_baseline_bottom_CTD.csv")
df_m_b_wq = pd.read_csv(r"MIKE_SkiveFjord_baseline_bottom_WQ.csv")
df_m_s_ctd = pd.read_csv(r"MIKE_SkiveFjord_baseline_surface_CTD.csv")
df_m_s_wq = pd.read_csv(r"MIKE_SkiveFjord_baseline_surface_WQ.csv")

# Correcting Time Format
df_ctd['Dato'] = pd.to_datetime(df_ctd['Dato'], format="%Y%m%d")
df_wq['Startdato']=pd.to_datetime(df_wq['Startdato'], format='%Y%m%d')


df_m_b_ctd['datetime'] = pd.to_datetime(df_m_b_ctd['datetime'], format="%Y-%m-%d %H:%M")
df_m_b_wq['datetime'] = pd.to_datetime(df_m_b_wq['datetime'], format="%Y-%m-%d %H:%M")
df_m_s_ctd['datetime'] = pd.to_datetime(df_m_s_ctd['datetime'], format="%d-%m-%Y %H:%M")
df_m_s_wq['datetime'] = pd.to_datetime(df_m_s_wq['datetime'], format="%Y-%m-%d %H:%M")


# Removing outliers from dataframes
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# Salinity

# Extract salinity rows for ObservationsStedNavn VIB3727-00001
df_sal = df_ctd[(df_ctd["Parameter"] == "Salinitet") & (df_ctd["ObservationsStedNavn"] == "VIB3727-00001")] 


df_sal_sur = df_sal.loc[df_sal.groupby('Dato')['Dybde (m)'].idxmin()]        # surface salinity NOVANA
df_sal_bot = df_sal.loc[df_sal.groupby('Dato')['Dybde (m)'].idxmax()]        # bottom salinity NOVANA


# Remove outliers from salinity dataframes
df_sal_sur = remove_outliers(df_sal_sur, 'KorrigeretResultat')
df_sal_bot = remove_outliers(df_sal_bot, 'KorrigeretResultat')

df_m_b_ctd_sal = remove_outliers(df_m_b_ctd, 'Salinity_psu')
df_m_s_ctd_sal = remove_outliers(df_m_s_ctd, 'Salinity_psu')


# Plotting Surface Salinity over Time
plt.figure()

plt.subplot(2, 1, 1)

plt.plot(df_m_s_ctd_sal['datetime'], df_m_s_ctd_sal['Salinity_psu'], marker='o', markersize=2, label='Mike Sur Sal')

plt.plot(df_sal_sur['Dato'], df_sal_sur['KorrigeretResultat'], marker='o', markersize=2, color='r', label='NOVANA Sur Sal')

plt.xlabel('Date')
plt.title('(a) Surface Salinity')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # the period when data is available for both datasets
plt.ylabel('Salinity (PSU)')
plt.legend()
plt.grid(True)

# Plotting Bottom Salinity over Time

plt.subplot(2, 1, 2)
plt.plot(df_m_b_ctd_sal['datetime'], df_m_b_ctd_sal['Salinity_psu'], marker='o', markersize=2, label='Mike Bot Sal')

plt.plot(df_sal_bot['Dato'], df_sal_bot['KorrigeretResultat'], marker='o', markersize=2, label='NOVANA Bot Sal')

plt.xlabel('Date')
plt.title('(b) Bottom Salinity')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # the period when data is available for both datasets
plt.ylabel('Salinity (PSU)')
plt.legend()
plt.grid(True)

plt.tight_layout()

# ---------------------------------------------------------------------------------------------------------------


# Temperature

# Extract Temperature rows for ObservationsStedNavn VIB3727-00001
df_tem = df_ctd[(df_ctd["Parameter"] == "Temperatur") & (df_ctd["ObservationsStedNavn"] == "VIB3727-00001")]


df_tem_sur = df_tem.loc[df_tem.groupby('Dato')['Dybde (m)'].idxmin()]
df_tem_bot = df_tem.loc[df_tem.groupby('Dato')['Dybde (m)'].idxmax()]

# Remove outliers from temperature dataframes
df_tem_sur = remove_outliers(df_tem_sur, 'KorrigeretResultat')
df_tem_bot = remove_outliers(df_tem_bot, 'KorrigeretResultat')



# Plotting Surface Temperature over Time
plt.figure()


plt.subplot(2, 1, 1)
plt.plot(df_m_s_ctd['datetime'], df_m_s_ctd['Temperature_degC'], label='Mike Sur Temp' )

plt.plot(df_tem_sur['Dato'], df_tem_sur['KorrigeretResultat'], marker='o', markersize=2, color='r', label='NOVANA Sur Temp')

plt.xlabel('Date')
plt.title('(c) Surface Temperature')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # period when data is available for both datasets
plt.ylabel('Temperature (°C)')
plt.legend()
plt.grid(True)


# Plotting Bottom Temperature over Time

plt.subplot(2, 1, 2)
plt.plot(df_m_b_ctd['datetime'], df_m_b_ctd['Temperature_degC'], label='Mike Bot Temp')

plt.plot(df_tem_bot['Dato'], df_tem_bot['KorrigeretResultat'], marker='o', markersize=2, label='NOVANA Bot Temp')

plt.xlabel('Date')
plt.title('(d) Bottom Temperature')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # period when data is available for both datasets
plt.ylabel('Temperature (°C)')
plt.legend()
plt.grid(True)

plt.tight_layout()

# --------------------------------------------------------------------------------------------------------

# Chlorophyll a

df_chl = df_wq[(df_wq["Parameter"] == "Klorofyl a") & (df_wq["ObservationsStedNavn"] == "VIB3727-00001")]


df_chl_sur = df_chl.loc[df_chl.groupby('Startdato')['GennemsnitsDybde_m'].idxmin()]
df_chl_bot = df_chl.loc[df_chl.groupby('Startdato')['GennemsnitsDybde_m'].idxmax()]


# remove outliers from chlorophyll a dataframes
df_chl_sur = remove_outliers(df_chl_sur, 'Resultat')
df_chl_bot = remove_outliers(df_chl_bot, 'Resultat') 



# Plotting Surface Chlorophyll a over Time
plt.figure()

plt.subplot(2, 1, 1)
plt.plot(df_m_s_wq['datetime'], df_m_s_wq['Chlorophyll_a_ug_L'], label='Mike Chl-a Sur')

plt.plot(df_chl_sur['Startdato'], df_chl_sur['Resultat'], color='r', marker='o', markersize=2, label='NOVANA Chl-a Sur')

plt.xlabel('Date')
plt.title('(a) Surface Chlorophyll a')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # example period
plt.ylabel('Chlorophyll a (ug/L)')
plt.ylim(top=65)
plt.legend()
plt.grid(True)

# Plotting Bottom Chlorophyll a over Time

plt.subplot(2, 1, 2)
plt.plot(df_m_b_wq['datetime'], df_m_b_wq['Chlorophyll_a_ug_L'], label='Mike Chl-a Bot')

plt.plot(df_chl_bot['Startdato'], df_chl_bot['Resultat'], marker='o', markersize=2, label='NOVANA Chl-a Bot')

plt.xlabel('Date')
plt.title('(b) Bottom Chlorophyll a')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # example period
plt.ylabel('Chlorophyll a (ug/L)')
plt.legend()
plt.grid(True)
plt.tight_layout()


# --------------------------------------------------------------------------------------------------------

# Oxygen 

df_ox = df_wq[(df_wq["Parameter"] == "Oxygen indhold") & (df_wq["ObservationsStedNavn"] == "VIB3727-00001")]


df_ox_sur = df_ox.loc[df_ox.groupby('Startdato')['GennemsnitsDybde_m'].idxmin()]
df_ox_bot = df_ox.loc[df_ox.groupby('Startdato')['GennemsnitsDybde_m'].idxmax()]


# Plotting Surface Oxygen indhold over Time
plt.figure()


plt.subplot(2, 1, 1)
plt.plot(df_m_s_wq['datetime'], df_m_s_wq['DO_mg_L'], label='Mike O2 Sur')

plt.plot(df_ox_sur['Startdato'], df_ox_sur['Resultat'], color='r', marker='o', markersize=2, label='NOVANA O2 Sur')

plt.xlabel('Date')
plt.title('(c) Surface Oxygen over Time')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # example period
plt.ylabel('Oxygen (mg/L)')
plt.legend()
plt.grid(True)

# Plotting Bottom Oxygen over Time

plt.subplot(2, 1, 2)
plt.plot(df_m_b_wq['datetime'], df_m_b_wq['DO_mg_L'], label='Mike O2 Bot')

plt.plot(df_ox_bot['Startdato'], df_ox_bot['Resultat'], marker='o', markersize=2, label='NOVANA O2 Bot')

plt.xlabel('Date')
plt.title('(d) Bottom Oxygen over Time')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # example period
plt.ylabel('Oxygen (mg/L)')
plt.legend()
plt.grid(True)
plt.tight_layout()

# --------------------------------------------------------------------------------------------------------

# TN 

df_tn = df_wq[(df_wq["Parameter"] == "Nitrogen,total N") & (df_wq["ObservationsStedNavn"] == "VIB3727-00001")]


df_tn_sur = df_tn.loc[df_tn.groupby('Startdato')['GennemsnitsDybde_m'].idxmin()]
df_tn_bot = df_tn.loc[df_tn.groupby('Startdato')['GennemsnitsDybde_m'].idxmax()]


# Remove outliers from total nitrogen dataframes
df_tn_bot = remove_outliers(df_tn_bot, 'Resultat')
df_tn_sur = remove_outliers(df_tn_sur, 'Resultat')

# Plotting Surface Total Nitrogen over Time
plt.figure()


plt.subplot(2, 1, 1)
plt.plot(df_m_s_wq['datetime'], df_m_s_wq['TotalN_mg_L'], label='Mike TN Sur')

plt.plot(df_tn_sur['Startdato'], df_tn_sur['Resultat']/1000 , color='r', marker='o', markersize=2, label='NOVANA TN Sur')

plt.xlabel('Date')
plt.title('(a) Surface Total Nitrogen')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # example period
plt.ylabel('Total Nitrogen (mg/L)')
plt.legend()
plt.grid(True)

# Plotting Bottom Total Nitrogen over Time

plt.subplot(2, 1, 2)
plt.plot(df_m_b_wq['datetime'], df_m_b_wq['TotalN_mg_L'], label='Mike TN Bot')

plt.plot(df_tn_bot['Startdato'], df_tn_bot['Resultat']/1000, marker='o', markersize=2, label='NOVANA TN Bot')

plt.xlabel('Date')
plt.title('(b) Bottom Total Nitrogen')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # example period
plt.ylabel('Total Nitrogen (mg/L)')
plt.legend()
plt.grid(True)
plt.tight_layout()


# --------------------------------------------------------------------------------------------------------


# TP

df_tp = df_wq[(df_wq["Parameter"] == "Phosphor, total-P") & (df_wq["ObservationsStedNavn"] == "VIB3727-00001")]


df_tp_sur = df_tp.loc[df_tp.groupby('Startdato')['GennemsnitsDybde_m'].idxmin()]
df_tp_bot = df_tp.loc[df_tp.groupby('Startdato')['GennemsnitsDybde_m'].idxmax()]


# Remove outliers from total phosphorus dataframes
df_tp_bot = remove_outliers(df_tp_bot, 'Resultat')
df_tp_sur = remove_outliers(df_tp_sur, 'Resultat')

# Plotting Surface Total Phosphorus over Time
plt.figure()


plt.subplot(2, 1, 1)
plt.plot(df_m_s_wq['datetime'], df_m_s_wq['TotalP_mg_L'], label='Mike TP Sur')

plt.plot(df_tp_sur['Startdato'], df_tp_sur['Resultat']/1000 , color='r', marker='o', markersize=2, label='NOVANA TP Sur')

plt.xlabel('Date')
plt.title('(c) Surface Total Phosphorus')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # period when data is available for both datasets
plt.ylabel('Total Phosphorus (mg/L)')
plt.ylim(top=0.3)
plt.legend()
plt.grid(True)

# Plotting Bottom Total Phosphorus over Time

plt.subplot(2, 1, 2)
plt.plot(df_m_b_wq['datetime'], df_m_b_wq['TotalP_mg_L'], label='Mike TP Bot')

plt.plot(df_tp_bot['Startdato'], df_tp_bot['Resultat']/1000, marker='o', markersize=2, label='NOVANA TP Bot')

plt.xlabel('Date')
plt.title('(d) Bottom Total Phosphorus')
plt.xlim(pd.to_datetime('2010-01-01'), pd.to_datetime('2017-01-01'))  # period when data is available for both datasets
plt.ylabel('Total Phosphorus (mg/L)')
plt.ylim(top=0.6)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()

# --------------------------------------------------------------------------------------------------------


# Q 2.2

# Model Performance Metrics

# Surface Salinity
mike_daily_sal_sur = df_m_s_ctd.copy()
mike_daily_sal_sur['date'] = mike_daily_sal_sur['datetime'].dt.date
mike_daily_sal_sur = mike_daily_sal_sur.groupby('date')['Salinity_psu'].mean().reset_index()

# use df_sal_sur (NOVANA surface salinity)
df_sal_sur['date'] = df_sal_sur['Dato'].dt.date
novana_sal_sur = df_sal_sur[['date', 'KorrigeretResultat']].rename(columns={'KorrigeretResultat': 'sal_obs'})

merged_sal_sur = pd.merge(mike_daily_sal_sur, novana_sal_sur, on='date', how='inner').dropna()
obs_sal_sur = merged_sal_sur['sal_obs'].values
pred_sal_sur = merged_sal_sur['Salinity_psu'].values

bias_sal_sur = np.mean(pred_sal_sur - obs_sal_sur)
rmse_sal_sur = np.sqrt(mean_squared_error(obs_sal_sur, pred_sal_sur))
r2_sal_sur = r2_score(obs_sal_sur, pred_sal_sur)

print("Surface Salinity Metrics:")
print(f"Bias: {bias_sal_sur:.3f} PSU")
print(f"RMSE: {rmse_sal_sur:.3f} PSU")
print(f"R²: {r2_sal_sur:.3f}")
print(f"Matched points: {len(obs_sal_sur)}\n")

# Bottom Salinity
mike_daily_sal_bot = df_m_b_ctd.copy()
mike_daily_sal_bot['date'] = mike_daily_sal_bot['datetime'].dt.date
mike_daily_sal_bot = mike_daily_sal_bot.groupby('date')['Salinity_psu'].mean().reset_index()

df_sal_bot['date'] = df_sal_bot['Dato'].dt.date
novana_sal_bot = df_sal_bot[['date', 'KorrigeretResultat']].rename(columns={'KorrigeretResultat': 'sal_obs'})

merged_sal_bot = pd.merge(mike_daily_sal_bot, novana_sal_bot, on='date', how='inner').dropna()
obs_sal_bot = merged_sal_bot['sal_obs'].values
pred_sal_bot = merged_sal_bot['Salinity_psu'].values

bias_sal_bot = np.mean(pred_sal_bot - obs_sal_bot)
rmse_sal_bot = np.sqrt(mean_squared_error(obs_sal_bot, pred_sal_bot))
r2_sal_bot = r2_score(obs_sal_bot, pred_sal_bot)

print("Bottom Salinity Metrics:")
print(f"Bias: {bias_sal_bot:.3f} PSU")
print(f"RMSE: {rmse_sal_bot:.3f} PSU")
print(f"R²: {r2_sal_bot:.3f}")
print(f"Matched points: {len(obs_sal_bot)}\n")



# Temperature

# Surface Temperature
mike_daily_tem_sur = df_m_s_ctd.copy()
mike_daily_tem_sur['date'] = mike_daily_tem_sur['datetime'].dt.date
mike_daily_tem_sur = mike_daily_tem_sur.groupby('date')['Temperature_degC'].mean().reset_index()

# use df_temp_sur (NOVANA surface temperature)
df_tem_sur['date'] = df_tem_sur['Dato'].dt.date
novana_temp_sur = df_tem_sur[['date', 'KorrigeretResultat']].rename(columns={'KorrigeretResultat': 'temp_obs'})

merged_temp_sur = pd.merge(mike_daily_tem_sur, novana_temp_sur, on='date', how='inner').dropna()
obs_temp_sur = merged_temp_sur['temp_obs'].values
pred_temp_sur = merged_temp_sur['Temperature_degC'].values

bias_temp_sur = np.mean(pred_temp_sur - obs_temp_sur)
rmse_temp_sur = np.sqrt(mean_squared_error(obs_temp_sur, pred_temp_sur))
r2_temp_sur = r2_score(obs_temp_sur, pred_temp_sur)

print("Surface Temperature Metrics:")
print(f"Bias: {bias_temp_sur:.3f} °C")
print(f"RMSE: {rmse_temp_sur:.3f} °C")
print(f"R²: {r2_temp_sur:.3f}")
print(f"Matched points: {len(obs_temp_sur)}\n")

# Bottom Temperature
mike_daily_tem_bot = df_m_b_ctd.copy()
mike_daily_tem_bot['date'] = mike_daily_tem_bot['datetime'].dt.date
mike_daily_tem_bot = mike_daily_tem_bot.groupby('date')['Temperature_degC'].mean().reset_index()

df_tem_bot['date'] = df_tem_bot['Dato'].dt.date
novana_temp_bot = df_tem_bot[['date', 'KorrigeretResultat']].rename(columns={'KorrigeretResultat': 'temp_obs'})

merged_temp_bot = pd.merge(mike_daily_tem_bot, novana_temp_bot, on='date', how='inner').dropna()
obs_temp_bot = merged_temp_bot['temp_obs'].values
pred_temp_bot = merged_temp_bot['Temperature_degC'].values

bias_temp_bot = np.mean(pred_temp_bot - obs_temp_bot)
rmse_temp_bot = np.sqrt(mean_squared_error(obs_temp_bot, pred_temp_bot))
r2_temp_bot = r2_score(obs_temp_bot, pred_temp_bot)

print("Bottom Temperature Metrics:")
print(f"Bias: {bias_temp_bot:.3f} °C")
print(f"RMSE: {rmse_temp_bot:.3f} °C")
print(f"R²: {r2_temp_bot:.3f}")
print(f"Matched points: {len(obs_temp_bot)}\n")


# Chlorophyll a

# Prepare MIKE surface data: resample to daily means
mike_daily_chl_sur = df_m_s_wq.copy()
mike_daily_chl_sur['date'] = mike_daily_chl_sur['datetime'].dt.date
mike_daily_chl_sur = mike_daily_chl_sur.groupby('date')['Chlorophyll_a_ug_L'].mean().reset_index()


# Prepare NOVANA surface data
df_chl_sur['date'] = df_chl_sur['Startdato'].dt.date
novana_chl_sur = df_chl_sur[['date', 'Resultat']].rename(columns={'Resultat': 'chl_obs'})

# Merge on date
merged_chl_sur = pd.merge(mike_daily_chl_sur, novana_chl_sur, on='date', how='inner').dropna()

# Extract arrays
obs = merged_chl_sur['chl_obs'].values
pred = merged_chl_sur['Chlorophyll_a_ug_L'].values

# Calculate metrics
bias = np.mean(pred - obs)
rmse = np.sqrt(mean_squared_error(obs, pred))
r2 = r2_score(obs, pred)

print(f"Surface Chlorophyll a Metrics:")
print(f"Bias: {bias:.3f} µg/L")
print(f"RMSE: {rmse:.3f} µg/L")
print(f"R²: {r2:.3f}")
print(f"Number of matched points: {len(obs)}\n")



# Bottom Chlorophyll a
mike_daily_chl_bot = df_m_b_wq.copy()
mike_daily_chl_bot['date'] = mike_daily_chl_bot['datetime'].dt.date
mike_daily_chl_bot = mike_daily_chl_bot.groupby('date')['Chlorophyll_a_ug_L'].mean().reset_index()

df_chl_bot['date'] = df_chl_bot['Startdato'].dt.date
novana_chl_bot = df_chl_bot[['date', 'Resultat']].rename(columns={'Resultat': 'chl_obs'})

merged_chl_bot = pd.merge(mike_daily_chl_bot, novana_chl_bot, on='date', how='inner').dropna()

obs_bot = merged_chl_bot['chl_obs'].values
pred_bot = merged_chl_bot['Chlorophyll_a_ug_L'].values

bias_chl_bot = np.mean(pred_bot - obs_bot)
rmse_chl_bot = np.sqrt(mean_squared_error(obs_bot, pred_bot))
r2_chl_bot = r2_score(obs_bot, pred_bot)

print("Bottom Chlorophyll a Metrics:")
print(f"Bias: {bias_chl_bot:.3f} µg/L")
print(f"RMSE: {rmse_chl_bot:.3f} µg/L")
print(f"R²: {r2_chl_bot:.3f}")
print(f"Matched points: {len(obs_bot)}\n")


# Oxygen 

mike_daily_ox_sur = df_m_s_wq.copy()
mike_daily_ox_sur['date'] = mike_daily_ox_sur['datetime'].dt.date
mike_daily_ox_sur = mike_daily_ox_sur.groupby('date')['DO_mg_L'].mean().reset_index()


df_ox_sur['date'] = df_ox_sur['Startdato'].dt.date
novana_ox_sur = df_ox_sur[['date', 'Resultat']].rename(columns={'Resultat': 'ox_obs'})

# Merge on date
merged_ox_sur = pd.merge(mike_daily_ox_sur, novana_ox_sur, on='date', how='inner').dropna()

# Extract arrays
obs = merged_ox_sur['ox_obs'].values
pred = merged_ox_sur['DO_mg_L'].values

# Calculate metrics
bias = np.mean(pred - obs)
rmse = np.sqrt(mean_squared_error(obs, pred))
r2 = r2_score(obs, pred)

print(f"Surface Oxygen Metrics:")
print(f"Bias: {bias:.3f} mg/L")
print(f"RMSE: {rmse:.3f} mg/L")
print(f"R²: {r2:.3f}")
print(f"Number of matched points: {len(obs)}\n")



# Bottom Oxygen
mike_daily_ox_bot = df_m_b_wq.copy()
mike_daily_ox_bot['date'] = mike_daily_ox_bot['datetime'].dt.date
mike_daily_ox_bot = mike_daily_ox_bot.groupby('date')['DO_mg_L'].mean().reset_index()

df_ox_bot['date'] = df_ox_bot['Startdato'].dt.date
novana_ox_bot = df_ox_bot[['date', 'Resultat']].rename(columns={'Resultat': 'ox_obs'})

merged_ox_bot = pd.merge(mike_daily_ox_bot, novana_ox_bot, on='date', how='inner').dropna()

obs_bot = merged_ox_bot['ox_obs'].values
pred_bot = merged_ox_bot['DO_mg_L'].values

bias_ox_bot = np.mean(pred_bot - obs_bot)
rmse_ox_bot = np.sqrt(mean_squared_error(obs_bot, pred_bot))
r2_ox_bot = r2_score(obs_bot, pred_bot)

print("Bottom Oxygen Metrics:")
print(f"Bias: {bias_ox_bot:.3f} mg/L")
print(f"RMSE: {rmse_ox_bot:.3f} mg/L")
print(f"R²: {r2_ox_bot:.3f}")
print(f"Matched points: {len(obs_bot)}\n")


# Surface Total Nitrogen
mike_daily_n_sur = df_m_s_wq.copy()
mike_daily_n_sur['date'] = mike_daily_n_sur['datetime'].dt.date
mike_daily_n_sur = mike_daily_n_sur.groupby('date')['TotalN_mg_L'].mean().reset_index()

df_tn_sur['date'] = df_tn_sur['Startdato'].dt.date
novana_tn_sur = df_tn_sur[['date', 'Resultat']].rename(columns={'Resultat': 'n_obs'})

merged_tn_sur = pd.merge(mike_daily_n_sur, novana_tn_sur, on='date', how='inner').dropna()
obs_sur = merged_tn_sur['n_obs'].values*0.001  # convert µg/L to mg/L
pred_sur = merged_tn_sur['TotalN_mg_L'].values

bias_n_sur = np.mean(pred_sur - obs_sur)
rmse_n_sur = np.sqrt(mean_squared_error(obs_sur, pred_sur))
r2_n_sur = r2_score(obs_sur, pred_sur)

print("Surface Total Nitrogen Metrics:")
print(f"Bias: {bias_n_sur:.3f} mg/L")
print(f"RMSE: {rmse_n_sur:.3f} mg/L")
print(f"R²: {r2_n_sur:.3f}")
print(f"Matched points: {len(obs_sur)}\n")

# Bottom Total Nitrogen
mike_daily_n_bot = df_m_b_wq.copy()
mike_daily_n_bot['date'] = mike_daily_n_bot['datetime'].dt.date
mike_daily_n_bot = mike_daily_n_bot.groupby('date')['TotalN_mg_L'].mean().reset_index()

df_tn_bot['date'] = df_tn_bot['Startdato'].dt.date
novana_tn_bot = df_tn_bot[['date', 'Resultat']].rename(columns={'Resultat': 'n_obs'})

merged_n_bot = pd.merge(mike_daily_n_bot, novana_tn_bot, on='date', how='inner').dropna()
obs_bot = merged_n_bot['n_obs'].values*0.001  # convert µg/L to mg/L
pred_bot = merged_n_bot['TotalN_mg_L'].values

bias_n_bot = np.mean(pred_bot - obs_bot)
rmse_n_bot = np.sqrt(mean_squared_error(obs_bot, pred_bot))
r2_n_bot = r2_score(obs_bot, pred_bot)

print("Bottom Total Nitrogen Metrics:")
print(f"Bias: {bias_n_bot:.3f} mg/L")
print(f"RMSE: {rmse_n_bot:.3f} mg/L")
print(f"R²: {r2_n_bot:.3f}")
print(f"Matched points: {len(obs_bot)}\n")


# Phosphorus (total-P) at surface and bottom
mike_daily_p_sur = df_m_s_wq.copy()
mike_daily_p_sur['date'] = mike_daily_p_sur['datetime'].dt.date
mike_daily_p_sur = mike_daily_p_sur.groupby('date')['TotalP_mg_L'].mean().reset_index()

df_tp_sur['date'] = df_tp_sur['Startdato'].dt.date
novana_tp_sur = df_tp_sur[['date', 'Resultat']].rename(columns={'Resultat': 'p_obs'})

merged_tp_sur = pd.merge(mike_daily_p_sur, novana_tp_sur, on='date', how='inner').dropna()
obs_sur = merged_tp_sur['p_obs'].values*0.001  # convert µg/L to mg/L
pred_sur = merged_tp_sur['TotalP_mg_L'].values

bias_p_sur = np.mean(pred_sur - obs_sur)
rmse_p_sur = np.sqrt(mean_squared_error(obs_sur, pred_sur))
r2_p_sur = r2_score(obs_sur, pred_sur)

print("Surface Total Phosphorus Metrics:")
print(f"Bias: {bias_p_sur:.3f} mg/L")
print(f"RMSE: {rmse_p_sur:.3f} mg/L")
print(f"R²: {r2_p_sur:.3f}")
print(f"Matched points: {len(obs_sur)}\n")

# Bottom Total Phosphorus
mike_daily_p_bot = df_m_b_wq.copy()
mike_daily_p_bot['date'] = mike_daily_p_bot['datetime'].dt.date
mike_daily_p_bot = mike_daily_p_bot.groupby('date')['TotalP_mg_L'].mean().reset_index()

df_tp_bot['date'] = df_tp_bot['Startdato'].dt.date
novana_tp_bot = df_tp_bot[['date', 'Resultat']].rename(columns={'Resultat': 'p_obs'})

merged_tp_bot = pd.merge(mike_daily_p_bot, novana_tp_bot, on='date', how='inner').dropna()
obs_bot = merged_tp_bot['p_obs'].values*0.001  # convert µg/L to mg/L
pred_bot = merged_tp_bot['TotalP_mg_L'].values

bias_p_bot = np.mean(pred_bot - obs_bot)
rmse_p_bot = np.sqrt(mean_squared_error(obs_bot, pred_bot))
r2_p_bot = r2_score(obs_bot, pred_bot)

print("Bottom Total Phosphorus Metrics:")
print(f"Bias: {bias_p_bot:.3f} mg/L")
print(f"RMSE: {rmse_p_bot:.3f} mg/L")
print(f"R²: {r2_p_bot:.3f}")
print(f"Matched points: {len(obs_bot)}\n")
