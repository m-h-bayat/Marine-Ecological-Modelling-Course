import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


df_bs_b = pd.read_csv(r'MIKE_lovns_bottom_WQ_baseline.csv')
df_bs_s = pd.read_csv(r'MIKE_lovns_surface_WQ_baseline.csv')
df_sc1_b = pd.read_csv(r'MIKE_lovns_bottom_WQ_scen1.csv')
df_sc1_s = pd.read_csv(r'MIKE_lovns_surface_WQ_scen1.csv')
df_sc2_b = pd.read_csv(r'MIKE_lovns_bottom_WQ_scen2.csv')
df_sc2_s = pd.read_csv(r'MIKE_lovns_surface_WQ_scen2.csv')


# Scenario 1 : +20% riverine nutrient load

# Moving average window 
window1 = 24    # temporal resolution for baseline data is hourly but for scenario 1 is daily
window2 = 6


# Oxygen
bs_b_ox_ma  = (df_bs_b['DO_mg_L']*1000).rolling(window=window1, center=True).mean()
sc1_b_ox_ma = (df_sc1_b['DO_mg_L']*1000).rolling(window=window2, center=True).mean()
bs_s_ox_ma  = (df_bs_s['DO_mg_L']*1000).rolling(window=window1, center=True).mean()
sc1_s_ox_ma = (df_sc1_s['DO_mg_L']*1000).rolling(window=window2, center=True).mean()

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(pd.to_datetime(df_bs_b['datetime']), bs_b_ox_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc1_b['datetime']), sc1_b_ox_ma, label='Scenario 1')
plt.xlabel('Time')
plt.ylabel('Oxygen (mg/L)')
plt.title('(a) Bottom Oxygen')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-12-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.subplot(2, 1, 2)
plt.plot(pd.to_datetime(df_bs_s['datetime']), bs_s_ox_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc1_s['datetime']), sc1_s_ox_ma, label='Scenario 1')
plt.xlabel('Time')
plt.ylabel('Oxygen (mg/L)')
plt.title('(b) Surface Oxygen')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-12-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()



# Chlorophyll-a 

bs_b_chl_ma  = (df_bs_b['Chlorophyll_a_ug_L']).rolling(window=window1, center=True).mean()
sc1_b_chl_ma = (df_sc1_b['Chlorophyll_a_ug_L']).rolling(window=window2, center=True).mean()
bs_s_chl_ma  = (df_bs_s['Chlorophyll_a_ug_L']).rolling(window=window1, center=True).mean()
sc1_s_chl_ma = (df_sc1_s['Chlorophyll_a_ug_L']).rolling(window=window2, center=True).mean()

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(pd.to_datetime(df_bs_b['datetime']), bs_b_chl_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc1_b['datetime']), sc1_b_chl_ma, label='Scenario 1')
plt.xlabel('Time')
plt.ylabel('Chlorophyll-a (µg/L)')
plt.title('(a) Bottom Chlorophyll-a')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-12-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.subplot(2, 1, 2)
plt.plot(pd.to_datetime(df_bs_s['datetime']), bs_s_chl_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc1_s['datetime']), sc1_s_chl_ma, label='Scenario 1')
plt.xlabel('Time')
plt.ylabel('Chlorophyll-a (µg/L)')
plt.title('(b) Surface Chlorophyll-a')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-12-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# -----------------------------------------------------------------------------------------

# Scenario 2 : -100%  nutrient load

# Moving average window 
window1 = 24    # temporal resolution for baseline data is hourly but for scenario 1 is daily
window2 = 6

# Compute moving averages for Oxygen
bs_b_ox_ma  = (df_bs_b['DO_mg_L']*1000).rolling(window=window1, center=True).mean()
sc2_b_ox_ma = (df_sc2_b['DO_mg_L']*1000).rolling(window=window2, center=True).mean()
bs_s_ox_ma  = (df_bs_s['DO_mg_L']*1000).rolling(window=window1, center=True).mean()
sc2_s_ox_ma = (df_sc2_s['DO_mg_L']*1000).rolling(window=window2, center=True).mean()

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(pd.to_datetime(df_bs_b['datetime']), bs_b_ox_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc2_b['datetime']), sc2_b_ox_ma, label='Scenario 2')
plt.xlabel('Time')
plt.ylabel('Oxygen (mg/L)')
plt.title('(a) Bottom Oxygen')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-09-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.subplot(2, 1, 2)
plt.plot(pd.to_datetime(df_bs_s['datetime']), bs_s_ox_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc2_s['datetime']), sc2_s_ox_ma, label='Scenario 2')
plt.xlabel('Time')
plt.ylabel('Oxygen (mg/L)')
plt.title('(b) Surface Oxygen')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-09-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
  

# Scenario 2 : -100%  nutrient load

# Moving average window 
window1 = 24    # temporal resolution for baseline data is hourly but for scenario 1 is daily
window2 = 6

# Compute moving averages for Chlorophyll
bs_b_chl_ma  = (df_bs_b['Chlorophyll_a_ug_L']).rolling(window=window1, center=True).mean()
sc2_b_chl_ma = (df_sc2_b['Chlorophyll_a_ug_L']).rolling(window=window2, center=True).mean()
bs_s_chl_ma  = (df_bs_s['Chlorophyll_a_ug_L']).rolling(window=window1, center=True).mean()
sc2_s_chl_ma = (df_sc2_s['Chlorophyll_a_ug_L']).rolling(window=window2, center=True).mean()

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(pd.to_datetime(df_bs_b['datetime']), bs_b_chl_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc2_b['datetime']), sc2_b_chl_ma, label='Scenario 2')
plt.xlabel('Time')
plt.ylabel('Chlorophyll (µg/L)')
plt.title('(c) Bottom Chlorophyll')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-09-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.subplot(2, 1, 2)
plt.plot(pd.to_datetime(df_bs_s['datetime']), bs_s_chl_ma, label='Baseline')
plt.plot(pd.to_datetime(df_sc2_s['datetime']), sc2_s_chl_ma, label='Scenario 2')
plt.xlabel('Time')
plt.ylabel('Chlorophyll (µg/L)')
plt.title('(d) Surface Chlorophyll')
plt.xlim(pd.to_datetime('2010-05-01'), pd.to_datetime('2010-09-30'))
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


