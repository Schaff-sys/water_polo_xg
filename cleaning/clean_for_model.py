import pandas as pd
import numpy as np
import os 
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pathlib import Path


# Environment Setup
# -------------------
env_path = Path(__file__).resolve().parent.parent / ".env"

print("Loading environment variables from:", env_path)
load_dotenv(dotenv_path=env_path, override=True)

db_user = os.getenv("db_user")
db_password = os.getenv("db_password")
db_host = os.getenv("db_host")
db_port = os.getenv("db_port")

print(db_user, db_password, db_host, db_port)
db_name = os.getenv("db_name")


if not all([db_user, db_password, db_host, db_port, db_name]):
        raise ValueError("Variables de entorno incompletas.")

engine = create_engine(f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}")


# List of competition IDs
competition_ids = [
    2343, 2318, 2313, 2280, 2248, 2226, 2217, 2210,
    2201, 2179, 2124, 2116, 2113, 1038, 18
]

# Load all tables into DataFrames and store in a list
dfs = []
for comp_id in competition_ids:
    table_name = f"events_dates_merged_ordered_{comp_id}"
    df = pd.read_sql_query(f"SELECT * FROM {table_name};", con=engine)
    dfs.append(df)

# Concatenate all competition DataFrames into one
df_all = pd.concat(dfs, ignore_index=True)

df_shot = df_all[df_all['type'] == 'Shot'].copy()

df_shot.loc[:,'is_firstperiod'] = np.where(df_shot.loc[:,'period'] == 'First_Period', 1, 0)
df_shot.loc[:,'is_secondperiod'] = np.where(df_shot.loc[:,'period'] == 'Second_Period', 1, 0)
df_shot.loc[:,'is_thirdperiod'] = np.where(df_shot.loc[:,'period'] == 'Third_Period', 1, 0)
df_shot.loc[:,'is_fourthperiod'] = np.where(df_shot.loc[:,'period'] == 'Fourth_Period', 1, 0)
df_shot.loc[:,'is_overtime'] = np.where(df_shot.loc[:,'period'] == 'Overtime', 1, 0)

df_shot.loc[df_shot['minute'] == 0, 'time'] = df_shot['seconds']
df_shot.loc[df_shot['minute'] != 0, 'time'] = df_shot['minute'] * 60 + df_shot['seconds']

df_shot['timeadjusted'] = np.where(df_shot['is_firstperiod'] == 1, df_shot['time'] + 1440, df_shot['time'])
df_shot['timeadjusted'] = np.where(df_shot['is_secondperiod'] == 1, df_shot['timeadjusted'] + 960, df_shot['timeadjusted'])
df_shot['timeadjusted'] = np.where(df_shot['is_thirdperiod'] == 1, df_shot['timeadjusted'] + 480, df_shot['timeadjusted'])
df_shot['timeadjusted'] = np.where(df_shot['is_fourthperiod'] == 1, df_shot['timeadjusted'], df_shot['timeadjusted'])

time_diff = df_shot['time'].shift(1) - df_shot['time']
same_team = df_shot['team_id'].shift(1) == df_shot['team_id']

df_shot['is_rebound'] = ((time_diff < 5) & (time_diff > 0) & same_team).astype(int)

df_shot['time_between_shots'] = df_shot.groupby(['matchId', 'team_id'])['timeadjusted'].diff() * -1

df_shot.loc[:,'ispowerplay'] = np.where(df_shot['shot_type'] == 'Power_Play', 1, 0)
df_shot.loc[:,'isregularattack'] = np.where(df_shot['shot_type'] == 'Regular_Attack', 1, 0)
df_shot.loc[:,'ispenalty'] = np.where(df_shot['shot_type'] == 'Penalty', 1, 0)
df_shot.loc[:,'ispenaltyshootout'] = np.where(df_shot['shot_type'] == 'Penalty_Shootout', 1, 0)

df_shot['shot_isGoal'] = pd.to_numeric(df_shot['shot_isGoal'], errors='coerce').fillna(0).astype(int)

df_shot['total_goals'] = df_shot.groupby(['matchId', 'team_id'])['shot_isGoal'].cumsum() - df_shot['shot_isGoal']
df_shot['total_shots'] = df_shot.groupby(['matchId', 'team_id'])['shot_isGoal'].cumcount() 
df_shot['shot_conversion'] = df_shot['total_goals'] / df_shot['total_shots']
df_shot['shot_conversion'] = df_shot['shot_conversion'].fillna(0)  # primeros tiros





# Filtrar las columnas que deseas conservar
df_new = df_shot[['matchId', 'team_id', 'game_time_seconds', 'shot_locationX', 'shot_locationY', 'shot_isGoal', 'shot_isFastBreak', 'shot_isDirectFromFoul', 'is_firstperiod', 'is_secondperiod', 'is_thirdperiod', 'is_fourthperiod', 'is_overtime', 'time', 'timeadjusted', 'is_rebound', 'time_between_shots', 'ispowerplay', 'isregularattack', 'ispenalty', 'total_goals', 'total_shots', 'shot_conversion']]

# Ahora, puedes usar `dropna` sobre el DataFrame
df_new = df_new.dropna(subset=['shot_isDirectFromFoul', 'shot_isFastBreak', 'shot_locationX', 'shot_locationY', 'shot_isGoal'])

df_new.loc[:,'shot_isFastBreak'] = df_new['shot_isFastBreak'].astype(int)
df_new.loc[:,'shot_isDirectFromFoul'] = df_new['shot_isDirectFromFoul'].astype(int)

# Añadir una columna 'lado' según locationX
df_new['lado_derecho'] = np.where(df_new['shot_locationX'] > 0.5, '1', '0')

filtered_df = df_new

#Añadir una columna del angulo de lanzamiento
goal_center_x = 0.5
goal_center_y = 0
goal_width = 0.21
palo_izquierdo_x = goal_center_x - (goal_width / 2)
palo_derecho_x = goal_center_x + (goal_width / 2)

filtered_df.loc[:,'distance_to_goal'] = np.sqrt((filtered_df['shot_locationX'] - goal_center_x)**2 + (filtered_df['shot_locationY'] - goal_center_y)**2)
# Función para calcular el ángulo de un disparo
def calcular_angulo(location_x, location_y):
    angulo_izquierdo = np.arctan2(goal_center_y - location_y, palo_izquierdo_x - location_x)
    angulo_derecho = np.arctan2(goal_center_y - location_y, palo_derecho_x - location_x)
    angulo_total_radianes = abs(angulo_derecho - angulo_izquierdo)
    return np.degrees(angulo_total_radianes)  # Convertir a grados

# Aplicar la función a cada fila del DataFrame y crear nueva columna 'angulo_disparo'
filtered_df['angulo_disparo'] = filtered_df.apply(lambda row: calcular_angulo(row['shot_locationX'], row['shot_locationY']), axis=1)

# Convert angle to radians
filtered_df['angle_to_goal_rad'] = np.radians(filtered_df['angulo_disparo'])

# Avoid division by zero (clip cos values very small angles)
filtered_df.loc[:,'adjusted_distance'] = filtered_df['distance_to_goal'] / np.clip(np.cos(filtered_df['angle_to_goal_rad']), 0.01, None)

filtered_df = filtered_df.drop(columns=['angle_to_goal_rad'])

filtered_df.to_csv('filtered_shot_data.csv', index=False)

def main_save():
        engine = create_engine(f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}")
        
        filtered_df.to_sql(f'modelcleaneddataall', con=engine, if_exists='replace', index=False)

if __name__ == "__main__":
    main_save()

