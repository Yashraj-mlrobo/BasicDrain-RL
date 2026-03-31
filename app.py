import streamlit as st
import numpy as np
import time
from stable_baselines3 import PPO
import gymnasium as gym
from gymnasium import spaces

# --- 1. THE ENVIRONMENT (Must be included so the model knows the rules) ---
class CleanDrainEnvV2(gym.Env):
    def __init__(self, grid_size=10, max_steps=200, num_obstacles=5):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.num_obstacles = num_obstacles
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([grid_size-1, grid_size-1, grid_size-1, grid_size-1, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.blockage_pos = np.random.randint(0, self.grid_size, size=2)
        self.bot_pos = np.random.randint(0, self.grid_size, size=2)
        while np.array_equal(self.bot_pos, self.blockage_pos):
            self.bot_pos = np.random.randint(0, self.grid_size, size=2)
            
        self.obstacles = []
        for _ in range(self.num_obstacles):
            obs_pos = np.random.randint(0, self.grid_size, size=2)
            while np.array_equal(obs_pos, self.bot_pos) or np.array_equal(obs_pos, self.blockage_pos) or any(np.array_equal(obs_pos, o) for o in self.obstacles):
                obs_pos = np.random.randint(0, self.grid_size, size=2)
            self.obstacles.append(obs_pos)
        return self._get_obs(), {}

    def _get_sensor_data(self):
        sensors = [1.0, 1.0, 1.0, 1.0]
        if self.bot_pos[1] + 1 >= self.grid_size or any(np.array_equal([self.bot_pos[0], self.bot_pos[1] + 1], o) for o in self.obstacles): sensors[0] = -1.0
        if self.bot_pos[1] - 1 < 0 or any(np.array_equal([self.bot_pos[0], self.bot_pos[1] - 1], o) for o in self.obstacles): sensors[1] = -1.0
        if self.bot_pos[0] - 1 < 0 or any(np.array_equal([self.bot_pos[0] - 1, self.bot_pos[1]], o) for o in self.obstacles): sensors[2] = -1.0
        if self.bot_pos[0] + 1 >= self.grid_size or any(np.array_equal([self.bot_pos[0] + 1, self.bot_pos[1]], o) for o in self.obstacles): sensors[3] = -1.0
        return sensors

    def _get_obs(self):
        battery_level = 1.0 - (self.current_step / self.max_steps)
        sensors = self._get_sensor_data()
        return np.array([self.bot_pos[0], self.bot_pos[1], self.blockage_pos[0], self.blockage_pos[1], battery_level, sensors[0], sensors[1], sensors[2], sensors[3]], dtype=np.float32)

    def step(self, action):
        self.current_step += 1
        new_pos = self.bot_pos.copy()
        if action == 0:   new_pos[1] += 1 
        elif action == 1: new_pos[1] -= 1 
        elif action == 2: new_pos[0] -= 1 
        elif action == 3: new_pos[0] += 1 

        hit_obstacle = any(np.array_equal(new_pos, o) for o in self.obstacles)
        hit_wall = new_pos[0] < 0 or new_pos[0] >= self.grid_size or new_pos[1] < 0 or new_pos[1] >= self.grid_size

        if not (hit_obstacle or hit_wall):
            self.bot_pos = new_pos 

        terminated = np.array_equal(self.bot_pos, self.blockage_pos)
        truncated = self.current_step >= self.max_steps
        return self._get_obs(), 0, terminated, truncated, {}

# --- 2. STREAMLIT UI ---
st.set_page_config(page_title="CleanDrain Dashboard", layout="wide")
st.title("🤖 CleanDrain Autonomous Navigation")
st.markdown("Watch the Reinforcement Learning agent navigate the pipe network to clear blockages.")

# Load the brain
@st.cache_resource
def load_model():
    return PPO.load("best_model.zip")

try:
    model = load_model()
except Exception as e:
    st.error("Model not found! Please ensure 'best_model.zip' is in the same folder as this script.")
    st.stop()

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.header("Telemetry")
    start_btn = st.button("🚀 Run Simulation", use_container_width=True)
    status_text = st.empty()
    battery_bar = st.progress(100)
    step_counter = st.metric("Steps Taken", 0)

with col2:
    grid_display = st.empty()

def render_html_grid(env):
    """Creates a colorful visual grid."""
    html = '<div style="display: grid; grid-template-columns: repeat(10, 30px); gap: 2px;">'
    for y in range(env.grid_size - 1, -1, -1):
        for x in range(env.grid_size):
            if [x, y] == list(env.bot_pos):
                color = "#00FF00" # Green Bot
            elif [x, y] == list(env.blockage_pos):
                color = "#FF0000" # Red Blockage
            elif any([x, y] == list(o) for o in env.obstacles):
                color = "#555555" # Gray Debris
            else:
                color = "#001F3F" # Dark Blue Pipe
            html += f'<div style="width: 30px; height: 30px; background-color: {color}; border-radius: 4px;"></div>'
    html += '</div>'
    return html

if start_btn:
    env = CleanDrainEnvV2()
    obs, _ = env.reset()
    terminated, truncated = False, False
    
    status_text.info("Bot is navigating...")
    
    while not (terminated or truncated):
        # UI Updates
        grid_display.markdown(render_html_grid(env), unsafe_allow_html=True)
        step_counter.metric("Steps Taken", env.current_step)
        battery_bar.progress(int((1.0 - (env.current_step / env.max_steps)) * 100))
        
        # Bot makes a decision
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action.item())
        
        time.sleep(0.3) # Pause so we can watch it move

    # Final frame update
    grid_display.markdown(render_html_grid(env), unsafe_allow_html=True)
    if terminated:
        status_text.success("✅ Blockage Reached!")
    else:
        status_text.error("🔋 Battery Depleted. Mission Failed.")