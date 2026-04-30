import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.animation as animation
from dataclasses import dataclass
from typing import List, Optional
from scipy.signal import find_peaks

# ==========================================
# 1. Parameter and Geometry Definitions
# ==========================================

class AerofoilProfile:
    """Calculates and stores geometric and aerodynamic properties of a custom aerofoil."""
    def __init__(self, x_coords: np.ndarray, y_coords: np.ndarray, 
                 a_lift: float = 2 * np.pi, x_ac: float = 0.25):
        # Ensure the polygon is closed
        if x_coords[0] != x_coords[-1] or y_coords[0] != y_coords[-1]:
            x_coords = np.append(x_coords, x_coords[0])
            y_coords = np.append(y_coords, y_coords[0])
            
        self.x = x_coords
        self.y = y_coords
        self.a_lift = a_lift
        self.x_ac = x_ac
        self._calculate_properties()

    def _calculate_properties(self):
        """Calculates normalized Area, CG, and Inertia using polygon formulas."""
        x = self.x
        y = self.y
        
        # Shoelace formula for area
        a = x[:-1] * y[1:] - x[1:] * y[:-1]
        self.area = 0.5 * np.abs(np.sum(a))
        
        # Centroid (CG)
        self.x_cg = np.sum((x[:-1] + x[1:]) * a) / (6.0 * self.area)
        self.y_cg = np.sum((y[:-1] + y[1:]) * a) / (6.0 * self.area)
        
        # Area Moments of Inertia about origin
        Ixx = np.abs(np.sum((y[:-1]**2 + y[:-1]*y[1:] + y[1:]**2) * a) / 12.0)
        Iyy = np.abs(np.sum((x[:-1]**2 + x[:-1]*x[1:] + x[1:]**2) * a) / 12.0)
        
        # Translate to CG via Parallel Axis Theorem
        Ixx_cg = Ixx - self.area * self.y_cg**2
        Iyy_cg = Iyy - self.area * self.x_cg**2
        
        # Polar moment of inertia about CG
        self.I_polar = Ixx_cg + Iyy_cg

def generate_naca4(digits: str, n_points: int = 50) -> AerofoilProfile:
    """Generates coordinates for a NACA 4-digit aerofoil."""
    m = int(digits[0]) / 100.0
    p = int(digits[1]) / 10.0
    t = int(digits[2:]) / 100.0

    x = np.linspace(0, 1, n_points)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if p > 0:
        front = x <= p
        back = x > p
        yc[front] = (m / p**2) * (2 * p * x[front] - x[front]**2)
        dyc_dx[front] = (2 * m / p**2) * (p - x[front])
        yc[back] = (m / (1 - p)**2) * ((1 - 2 * p) + 2 * p * x[back] - x[back]**2)
        dyc_dx[back] = (2 * m / (1 - p)**2) * (p - x[back])

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    return AerofoilProfile(x_coords, y_coords)

@dataclass
class WingParams:
    profile: AerofoilProfile       
    n_sections: int = 5
    span: float = 5.0              
    chord: float = 1.0             
    rho_mat: float = 150.0         
    x_ea: float = 0.4              
    GJ: float = 10000.0            
    EI: float = 20000.0            
    rho_air: float = 1.225         

@dataclass
class SectionMassParams:
    m_extra: float = 0.0           
    d_extra: float = 0.0           

# ==========================================
# 2. Physics and Dynamics Engine
# ==========================================

class AeroelasticWing:
    def __init__(self, params: WingParams, point_masses: Optional[List[SectionMassParams]] = None):
        self.p = params
        self.N = params.n_sections
        self.dy = params.span / self.N
        self.point_masses = point_masses if point_masses else [SectionMassParams() for _ in range(self.N)]
        self._build_system_matrices()

    def _build_system_matrices(self):
        N = self.N
        c = self.p.chord
        prof = self.p.profile
        
        self.K_h = self.p.EI / (self.dy ** 3)  
        self.K_alpha = self.p.GJ / self.dy     
        
        self.M_sys = np.zeros((2*N, 2*N))
        self.K_sys = np.zeros((2*N, 2*N))
        
        # 1. Assemble Mass Matrix (Identical to before)
        for i in range(N):
            m_solid = self.p.rho_mat * (prof.area * c**2) * self.dy
            x_cg_solid = prof.x_cg * c
            ea_pos = self.p.x_ea * c
            d_cg = x_cg_solid - ea_pos 
            I_cg_solid = self.p.rho_mat * (prof.I_polar * c**4) * self.dy
            
            pm = self.point_masses[i]
            m_tot = m_solid + pm.m_extra
            S_alpha = m_solid * d_cg + pm.m_extra * pm.d_extra
            I_alpha = I_cg_solid + m_solid * (d_cg**2) + pm.m_extra * (pm.d_extra**2)
            
            self.M_sys[i, i] = m_tot
            self.M_sys[i, N+i] = S_alpha
            self.M_sys[N+i, i] = S_alpha
            self.M_sys[N+i, N+i] = I_alpha

        # 2. Assemble Stiffness Matrix (Right-Fixed, Left-Free)
        for i in range(N):
            if i < N - 1:
                # Spring connecting section i to i+1
                
                # Plunge stiffness coupling
                self.K_sys[i, i] += self.K_h
                self.K_sys[i+1, i+1] += self.K_h
                self.K_sys[i, i+1] -= self.K_h
                self.K_sys[i+1, i] -= self.K_h
                
                # Pitch stiffness coupling
                self.K_sys[N+i, N+i] += self.K_alpha
                self.K_sys[N+i+1, N+i+1] += self.K_alpha
                self.K_sys[N+i, N+i+1] -= self.K_alpha
                self.K_sys[N+i+1, N+i] -= self.K_alpha
            else:
                # Section N-1 (rightmost) is connected to the rigid wall
                self.K_sys[i, i] += self.K_h
                self.K_sys[N+i, N+i] += self.K_alpha

        self.M_inv = np.linalg.inv(self.M_sys)

    def get_aerodynamic_forces(self, V, state):
        N = self.N
        h, alpha, h_dot, alpha_dot = state[0:N], state[N:2*N], state[2*N:3*N], state[3*N:4*N]
        c = self.p.chord
        ea_frac = self.p.x_ea
        prof = self.p.profile
        
        q = 0.5 * self.p.rho_air * (V**2)
        alpha_eff = alpha + (h_dot / V) + ((0.75 * c - ea_frac * c) * alpha_dot / V)
        Lift = q * c * prof.a_lift * alpha_eff * self.dy
        
        ac_to_ea = (ea_frac - prof.x_ac) * c
        M_damp = - (np.pi * self.p.rho_air * V * (c**4) / 16) * alpha_dot * self.dy 
        Moment = Lift * ac_to_ea + M_damp
        
        F_aero = np.zeros(2*N)
        F_aero[0:N] = -Lift   
        F_aero[N:2*N] = Moment
        return F_aero

    def derivatives(self, t, state, V):
        pos = state[0:2*self.N]
        
        # Use np.copy to prevent mutating the solver's internal state array
        vel = np.copy(state[2*self.N:4*self.N]) 
        
        F_aero = self.get_aerodynamic_forces(V, state)
        
        # Calculate accelerations for all sections: a = M_inv * (F - K*x)
        accel = self.M_inv @ (F_aero - self.K_sys @ pos)
        
        # --- FIX: ENFORCE RIGID BOUNDARY CONDITION ---
        # The rightmost section (index N-1) is rigidly clamped to the wall.
        # We enforce this by nullifying its velocity and acceleration so it never moves.
        
        # Zero out velocity (so position doesn't change)
        vel[self.N - 1] = 0.0          # h_dot (plunge velocity of rightmost piece)
        vel[2 * self.N - 1] = 0.0      # alpha_dot (pitch velocity of rightmost piece)
        
        # Zero out acceleration (so velocity doesn't change)
        accel[self.N - 1] = 0.0        # h_ddot (plunge acceleration of rightmost piece)
        accel[2 * self.N - 1] = 0.0    # alpha_ddot (pitch acceleration of rightmost piece)
        
        return np.concatenate((vel, accel))
    
    
class Simulation:
    def __init__(self, wing: AeroelasticWing):
        self.wing = wing

    def run(self, V: float, t_end: float = 5.0, dt: float = 0.01):
        y0 = np.zeros(4 * self.wing.N)
        # Apply initial twist disturbance to the LEFTMOST piece (which is now the free tip)
        y0[self.wing.N] = 0.05  
        
        t_eval = np.arange(0, t_end, dt)
        sol = solve_ivp(fun=self.wing.derivatives, t_span=(0, t_end), y0=y0, 
                        t_eval=t_eval, args=(V,), method='RK45')
        return sol.t, sol.y

    def check_flutter(self, V: float, dt: float = 0.01) -> bool:
        """
        Determines if flutter occurs by verifying continuous divergence of oscillation peaks.
        """
        # Run a slightly longer simulation to ensure we get clear steady-state cycles
        t, y = self.run(V, t_end=10, dt=dt)
        
        # Extract tip pitch angle (assuming Left-Free configuration: index N)
        tip_alpha = y[self.wing.N, :]
        
        # Find the indices of local maxima in the absolute amplitude
        peaks, _ = find_peaks(np.abs(tip_alpha))
        
        # Edge Case: Static divergence (non-oscillatory exponential growth)
        # If there are barely any peaks, check if the tail end is just blowing up
        if len(peaks) < 4:
            return np.abs(tip_alpha[-1]) > 0.1 and np.abs(tip_alpha[-1]) > np.abs(tip_alpha[-2])
            
        # Discard the first 40% of peaks to let the initial disturbance transient settle
        steady_peaks = peaks[int(len(peaks) * 0.4):]
        
        # We need at least a few peaks in the steady-state to check a trend
        if len(steady_peaks) < 3:
            return False
            
        peak_amps = np.abs(tip_alpha[steady_peaks])
        peak_times = t[steady_peaks]
        
        # Check 1: Overall Trend (Linear Regression)
        # polyfit returns [slope, y-intercept]. A positive slope means the envelope is growing.
        slope, _ = np.polyfit(peak_times, peak_amps, 1)
        
        # Check 2: Strict Continuous Growth
        # Look at the last up to 4 peaks and ensure every single one is larger than the last
        num_final_peaks = min(4, len(peak_amps))
        last_diffs = np.diff(peak_amps[-num_final_peaks:]) 
        is_continuously_growing = np.all(last_diffs > 0)
        
        # Flutter requires a positive overall trend, strictly growing final cycles, 
        # and an amplitude above a tiny noise threshold.
        if slope > 1e-4 and is_continuously_growing and peak_amps[-1] > 1e-3:
            return True
            
        return False
    
# ==========================================
# 3. 3D Animation and Rendering
# ==========================================

def get_wing_geometry(wing: AeroelasticWing, state: np.ndarray):
    """Helper function to calculate 3D coordinates of the wing surface."""
    N = wing.N
    c = wing.p.chord
    dy = wing.dy
    x_ea = wing.p.x_ea * c
    prof = wing.p.profile
    
    h = state[0:N]
    alpha = state[N:2*N]
    
    x_base = (prof.x * c) - x_ea
    z_base = prof.y * c
    
    section_coords = []
    point_mass_coords = []
    
    for i in range(N):
        h_loc = h[i]
        a_loc = alpha[i]
        y_loc = i * dy + dy/2
        
        x_rot = x_base * np.cos(a_loc) + z_base * np.sin(a_loc)
        z_rot = -x_base * np.sin(a_loc) + z_base * np.cos(a_loc)
        z_final = z_rot - h_loc
        y_final = np.full_like(x_rot, y_loc)
        
        section_coords.append(np.column_stack((x_rot, y_final, z_final)))
        
        if wing.point_masses[i].m_extra > 0:
            pm = wing.point_masses[i]
            mx = pm.d_extra * np.cos(a_loc)
            mz = -pm.d_extra * np.sin(a_loc) - h_loc
            point_mass_coords.append({'y': y_loc, 'mx': mx, 'mz': mz, 'h_loc': h_loc})
            
    verts = []
    for i in range(N - 1):
        c1 = section_coords[i]
        c2 = section_coords[i+1]
        for j in range(len(c1) - 1):
            verts.append([c1[j], c2[j], c2[j+1], c1[j+1]])
            
    return verts, point_mass_coords

def animate_wing_3d(wing: AeroelasticWing, V: float, t: np.ndarray, y_history: np.ndarray, skip_frames: int = 2):
    """Creates a 3D animation of the wing over time."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    c = wing.p.chord
    
    poly = Poly3DCollection([], alpha=0.5, edgecolors='gray', facecolors='cyan', linewidths=0.2)
    ax.add_collection3d(poly)
    
    ax.set_xlim(-c, c)
    ax.set_ylim(0, wing.p.span)
    ax.set_zlim(-c, c)
    ax.set_xlabel('X (Chord) [m]')
    ax.set_ylabel('Y (Span) [m]')
    ax.set_zlabel('Z (Plunge) [m]')
    ax.set_box_aspect([1, wing.p.span/(2*c), 1]) 
    
    title = ax.set_title(f'Flutter Simulation - V: {V} m/s | Time: 0.00s')
    
    pm_lines = []
    for i in range(wing.N):
        line, = ax.plot([], [], [], color='k', linestyle='--', marker='o', 
                        markeredgecolor='red', markerfacecolor='red', markersize=8)
        pm_lines.append(line)
        
    def update(frame):
        idx = frame * skip_frames
        if idx >= len(t):
            idx = len(t) - 1
            
        state = y_history[:, idx]
        verts, pm_data = get_wing_geometry(wing, state)
        
        poly.set_verts(verts)
        title.set_text(f'Flutter Simulation - V: {V} m/s | Time: {t[idx]:.2f}s')
        
        pm_idx = 0
        for i in range(wing.N):
            if wing.point_masses[i].m_extra > 0:
                pd = pm_data[pm_idx]
                pm_lines[i].set_data(np.array([0, pd['mx']]), np.array([pd['y'], pd['y']]))
                pm_lines[i].set_3d_properties(np.array([-pd['h_loc'], pd['mz']]))
                pm_idx += 1
            
        return [poly, title] + pm_lines

    num_frames = len(t) // skip_frames
    ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=30, blit=False)
    plt.show()
    return ani


def find_flutter_velocity(sim: Simulation, v_min: float = 10.0, v_max: float = 150.0, tol: float = 0.5):
    """
    Uses binary search to efficiently find the exact flutter velocity boundary.
    
    Args:
        sim: The Simulation object.
        v_min: The lowest velocity to test (assumed stable).
        v_max: The highest velocity to test (assumed to flutter).
        tol: The search tolerance in m/s.
    """
    print(f"\n--- Starting Binary Search for Flutter Velocity ---")
    print(f"Search Space: {v_min} m/s to {v_max} m/s (Tolerance: ±{tol/2} m/s)\n")
    
    # 1. Verify the boundaries first
    if not sim.check_flutter(v_max, dt=0.02):
        print(f"Result: No flutter detected up to the maximum test velocity ({v_max} m/s).")
        return None
        
    if sim.check_flutter(v_min, dt=0.02):
        print(f"Result: System is already fluttering at the minimum test velocity ({v_min} m/s).")
        return v_min

    # 2. Perform the Binary Search
    iterations = 0
    while (v_max - v_min) > tol:
        iterations += 1
        v_mid = (v_min + v_max) / 2.0
        print(f"Iter {iterations:02d} | Testing V = {v_mid:6.2f} m/s... ", end="", flush=True)
        
        is_fluttering = sim.check_flutter(v_mid, dt=0.02)
        
        if is_fluttering:
            print("FLUTTER (Lowering ceiling)")
            v_max = v_mid  # Flutter happens at or below this speed
        else:
            print("Stable  (Raising floor)")
            v_min = v_mid  # Flutter happens above this speed

    # 3. Return the midpoint of the final tight bound
    flutter_boundary = (v_min + v_max) / 2.0
    print(f"\n=> Flutter boundary converged at V = {flutter_boundary:.2f} m/s after {iterations} iterations.")
    return flutter_boundary

def plot_tip_response(t: np.ndarray, state_history: np.ndarray, V: float, N: int):
    """
    Plots the time history of the plunge (h) and pitch (alpha) for the free tip.
    """
    # Extract states for the leftmost piece (index 0 is tip plunge, index N is tip pitch)
    tip_h = state_history[0, :]      
    tip_alpha = state_history[N, :]  
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    
    # Top Plot: Plunge (h)
    ax1.plot(t, tip_h, color='blue', linewidth=1.5)
    ax1.set_ylabel('Plunge, h [m]', color='blue', fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.set_title(f'Wing Tip Response at V = {V:.2f} m/s')
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Bottom Plot: Pitch (alpha)
    ax2.plot(t, tip_alpha, color='red', linewidth=1.5)
    ax2.set_xlabel('Time [s]', fontweight='bold')
    ax2.set_ylabel('Pitch, $\\alpha$ [rad]', color='red', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 4. Main Execution
# ==========================================

if __name__ == "__main__":
    # 1. Setup Custom Aerofoil and Wing Params
    custom_profile = generate_naca4("0012")
    base_params = WingParams(
        profile=custom_profile,
        n_sections=6,
        span=8.0,
        chord=1.5,
        rho_mat=100.0,  
        GJ=25000.0,
        EI=50000.0
    )
    
    # 2. Add an engine/fuel tank point mass to section 3
    masses = [SectionMassParams() for _ in range(base_params.n_sections)]
    
    # Add 25kg to the leading edge (-0.4m from EA) of EVERY section
    for i in range(base_params.n_sections):
        masses[i] = SectionMassParams(m_extra=2, d_extra=-0.1)
        
    wing = AeroelasticWing(base_params, point_masses=masses)
    
    
    wing = AeroelasticWing(base_params, point_masses=masses)
    sim = Simulation(wing)
    
    # 3. Find flutter using Binary Search
    # We set a tolerance of 0.5 m/s to get a highly accurate boundary
    flutter_velocity = find_flutter_velocity(sim, v_min=10.0, v_max=120.0, tol=0.5)
    
    if flutter_velocity is not None:
        print(f"\nGenerating data for boundary V = {flutter_velocity:.2f} m/s...")
        
        v_test = flutter_velocity + 0.5 
        t_hist, state_hist = sim.run(v_test, t_end=4.0, dt=0.01)
        
        print("Plotting tip response...")
        plot_tip_response(t_hist, state_hist, v_test, wing.N)
        
        print("Launching animation window...")
        ani = animate_wing_3d(
            wing=wing, 
            V=v_test,
            t=t_hist, 
            y_history=state_hist, 
            skip_frames=2
        )