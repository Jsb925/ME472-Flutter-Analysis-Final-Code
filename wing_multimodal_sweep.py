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



#########################################
from typing import List, Optional, Tuple
import scipy.linalg as la

def solve_nondimensional_flutter(base_params, m_extra: float, d_extra: float, 
                                 v_min: float = 1.0, v_max: float = 400.0, tol: float = 0.1):
    """
    Finds the flutter boundary using a 2D Typical Section approximation 
    matched to the 1st mode frequencies of a cantilever wing.
    """
    # 1. Extract base geometric and aerodynamic properties
    c = base_params.chord
    s_actual = base_params.span
    prof = base_params.profile
    rho = base_params.rho_air
    C_alpha = prof.a_lift
    
    # 2. Structural Mass & Inertia (PER UNIT SPAN for a 2D Typical Section)
    m_solid_2d = base_params.rho_mat * (prof.area * c**2)
    m_ext_2d = m_extra / s_actual  # Smear the extra mass across the span
    m_2d = m_solid_2d + m_ext_2d
    
    x_cg_solid = prof.x_cg * c
    ea_pos = base_params.x_ea * c
    d_cg = x_cg_solid - ea_pos 
    b_phys = ea_pos - (prof.x_ac * c)  
    
    S_alpha_2d = m_solid_2d * d_cg + m_ext_2d * d_extra
    a_phys = S_alpha_2d / m_2d if m_2d > 0 else 0.0  
    
    I_cg_solid_2d = base_params.rho_mat * (prof.I_polar * c**4)
    I_ea_2d = I_cg_solid_2d + m_solid_2d * (d_cg**2) + m_ext_2d * (d_extra**2)
    
    # 3. Calculate True Natural Frequencies for a Cantilever Beam
    # First Bending Mode: w_z = (3.516 / L^2) * sqrt(EI / m_per_length)
    omega_z = (3.516 / (s_actual**2)) * np.sqrt(base_params.EI / m_2d)
    
    # First Torsion Mode: w_theta = (pi / 2L) * sqrt(GJ / I_per_length)
    omega_theta = (np.pi / (2 * s_actual)) * np.sqrt(base_params.GJ / I_ea_2d)
    
    # Structural damping
    c_z = 1e-4  
    c_alpha = 1e-4

    # ==========================================
    # 4. CONVERT TO NONDIMENSIONAL PARAMETERS (Using 2D properties)
    # ==========================================
    mu = (4 * m_2d) / (rho * np.pi * c**2)
    sigma = omega_z / omega_theta
    r_sq = (4 * I_ea_2d) / (m_2d * c**2)
    
    a_bar = (2 * a_phys) / c
    b_bar = (2 * b_phys) / c
    
    # For a typical section, the aerodynamic span is just 1 unit
    s_bar = (2 * 1.0) / c 
    
    D_alpha = (4 * c_alpha) / (m_2d * c**2 * omega_theta)
    D_z = (4 * c_z) / (rho * np.pi * c**2 * omega_theta)

    def evaluate_polynomials(v_phys: float):
        # Reduced Velocity
        V = (2 * v_phys) / (c * omega_theta)
        
        # Aerodynamic helper terms
        A_s = (1 / np.pi) * V * s_bar * C_alpha
        A_bs = (1 / np.pi) * V * b_bar * s_bar * C_alpha
        A_v2_bs = (1 / np.pi) * V**2 * b_bar * s_bar * C_alpha
        
        # --- IMAGINARY POLYNOMIAL P_I(w_bar) ---
        C3 = -mu * D_alpha - mu * (r_sq + a_bar**2) * (D_z + A_s) + mu * a_bar * A_bs
        C1 = mu * sigma**2 * D_alpha + mu * r_sq * (D_z + A_s) - A_v2_bs * D_z
        
        if C3 == 0:
            return None, None
            
        w_bar_sq = -C1 / C3
        
        if w_bar_sq <= 0:
            return None, None  
            
        w_bar = np.sqrt(w_bar_sq)
        
        # --- REAL POLYNOMIAL P_R(w_bar) ---
        term4 = (mu**2 * r_sq) * (w_bar_sq**2)
        term2 = (-mu**2 * r_sq * (1 + sigma**2) - mu**2 * a_bar**2 * sigma**2 + (mu / np.pi) * V**2 * s_bar * C_alpha * (a_bar - b_bar)) * w_bar_sq
        term0 = mu**2 * r_sq * sigma**2 - (mu / np.pi) * sigma**2 * V**2 * b_bar * s_bar * C_alpha
        
        P_R = term4 + term2 + term0
        
        return P_R, (w_bar * omega_theta)

    # ==========================================
    # 5. BINARY SEARCH FOR FLUTTER BOUNDARY
    # ==========================================
    pr_min, _ = evaluate_polynomials(v_min)
    pr_max, _ = evaluate_polynomials(v_max)
    
    if pr_min is None or pr_max is None:
        return None, None
        
    if pr_min * pr_max > 0:
        return None, None
        
    iterations = 0
    flutter_omega_phys = 0.0
    
    while (v_max - v_min) > tol:
        iterations += 1
        v_mid = (v_min + v_max) / 2.0
        pr_mid, omega_mid = evaluate_polynomials(v_mid)
        
        if pr_mid is None:
            v_min = v_mid 
            continue
            
        if pr_min * pr_mid <= 0:
            v_max = v_mid
            pr_max = pr_mid
        else:
            v_min = v_mid
            pr_min = pr_mid
            
        flutter_omega_phys = omega_mid

    flutter_V_phys = (v_min + v_max) / 2.0
    return flutter_V_phys, flutter_omega_phys
    
# ==========================================
# 4. Main Execution
# ==========================================

def set_stiffness_from_frequencies(base_params, masses, target_omega_z, target_omega_theta):
    """Calculates and sets EI and GJ to achieve target natural frequencies."""
    c = base_params.chord
    s = base_params.span
    prof = base_params.profile
    
    # Base wing mass and inertia properties (entire wing)
    m_solid = base_params.rho_mat * (prof.area * c**2) * s
    x_cg_solid = prof.x_cg * c
    ea_pos = base_params.x_ea * c
    d_cg = x_cg_solid - ea_pos 
    I_cg_solid = base_params.rho_mat * (prof.I_polar * c**4) * s
    
    # Aggregate the extra point masses across all sections
    m_extra_tot = sum(pm.m_extra for pm in masses)
    
    # Parallel axis theorem for the extra masses about the Elastic Axis
    I_extra_tot = sum(pm.m_extra * (pm.d_extra**2) for pm in masses)
    
    # Total effective mass and inertia
    m_total = m_solid + m_extra_tot
    I_ea_total = I_cg_solid + m_solid * (d_cg**2) + I_extra_tot
    
    # 1. Back-calculate EI from omega_z
    # omega_z = sqrt(k_z / m_total)  =>  k_z = m_total * omega_z^2
    # k_z = 3 * EI / s^3             =>  EI = (k_z * s^3) / 3
    k_z_req = m_total * (target_omega_z**2)
    base_params.EI = (k_z_req * (s**3)) / 3.0
    
    # 2. Back-calculate GJ from omega_theta
    # omega_theta = sqrt(k_alpha / I_ea_total) => k_alpha = I_ea_total * omega_theta^2
    # k_alpha = GJ / s                         => GJ = k_alpha * s
    k_alpha_req = I_ea_total * (target_omega_theta**2)
    base_params.GJ = k_alpha_req * s
def run_frequency_sweep(base_params, masses, omega_z_vals, omega_theta_vals):
    """Sweeps through natural frequencies and compares both flutter solvers."""
    results_sim = np.zeros((len(omega_z_vals), len(omega_theta_vals)))
    results_nd = np.zeros((len(omega_z_vals), len(omega_theta_vals)))

    # Total aggregated extra mass for the ND solver
    m_ext_tot = sum(pm.m_extra for pm in masses)
    
    # Mass-weighted average for d_extra (in case sections have different offsets)
    if m_ext_tot > 0:
        d_ext_avg = sum(pm.m_extra * pm.d_extra for pm in masses) / m_ext_tot
    else:
        d_ext_avg = 0.0

    for i, wz in enumerate(omega_z_vals):
        for j, wt in enumerate(omega_theta_vals):
            print(f"\n>>> Testing Frequencies | omega_z: {wz:.1f} rad/s | omega_theta: {wt:.1f} rad/s")
            
            # 1. Update EI and GJ to match the target frequencies
            set_stiffness_from_frequencies(base_params, masses, wz, wt)
            
            # 2. Time-Domain Simulation Sweep
            wing = AeroelasticWing(base_params, point_masses=masses)
            sim = Simulation(wing)
            v_sim = find_flutter_velocity(sim, v_min=10.0, v_max=250.0, tol=1.0)
            results_sim[i, j] = v_sim if v_sim else np.nan

            # 3. Nondimensional Solver Sweep
            v_nd, _ = solve_nondimensional_flutter(
                base_params=base_params, 
                m_extra=m_ext_tot, 
                d_extra=d_ext_avg, 
                v_min=1.0, v_max=250.0, tol=0.1
            )
            results_nd[i, j] = v_nd if v_nd else np.nan

    return results_sim, results_nd
import math

def plot_frequency_sweep_results(omega_theta_vals, omega_z_vals, res_sim, res_nd):
    """Generates subplots for each omega_z value comparing the solvers."""
    n_plots = len(omega_z_vals)
    
    # Calculate an aesthetically pleasing grid (max 2 columns)
    cols = 2 if n_plots > 1 else 1
    rows = math.ceil(n_plots / cols)
    
    # Create the figure and subplots with shared axes for easy comparison
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), sharex=True, sharey=True)
    
    # Flatten axes array for easy iteration (handles 1D and 2D arrays safely)
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    
    for i, wz in enumerate(omega_z_vals):
        ax = axes[i]
        color = colors[i % len(colors)]
        
        # Plot Time-Domain Simulation (Solid line, Circles)
        ax.plot(omega_theta_vals, res_sim[i, :], marker='o', linestyle='-', color=color, linewidth=2,
                label='Time-Domain Simulation')
        
        # Plot Nondimensional Solver (Dashed line, Squares)
        ax.plot(omega_theta_vals, res_nd[i, :], marker='s', linestyle='--', color=color, linewidth=2, alpha=0.7,
                label='Nondimensional Solver')
                
        ax.set_title(f'$\\omega_z$ = {wz:.1f} rad/s', fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='best', shadow=True)
        
        # Add x-labels only to the bottom row
        if i >= n_plots - cols:
            ax.set_xlabel("Pitch Frequency, $\\omega_\\theta$ [rad/s]", fontweight='bold')
        
        # Add y-labels only to the first column
        if i % cols == 0:
            ax.set_ylabel("Flutter Velocity (m/s)", fontweight='bold')

    # Clean up: hide any unused subplots if n_plots doesn't perfectly fill the grid
    for j in range(n_plots, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Flutter Speed vs. Pitch Natural Frequency ($\\omega_\\theta$)", 
                 fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.subplots_adjust(top=0.92) # Make room for the main title
    plt.show()
    
# ==========================================
# Main Execution Block
# ==========================================
if __name__ == "__main__":
    # 1. Setup Base Configuration
    custom_profile = generate_naca4("0012")
    base_params = WingParams(
        profile=custom_profile,
        n_sections=6,
        span=8.0,
        chord=1.5,
        rho_mat=100.0,
        x_ea=0.4
    )
    
    # 2. Setup Point Masses (2kg at LE for every section)
    masses = [SectionMassParams(m_extra=2, d_extra=-0.1) for _ in range(base_params.n_sections)]

    # 3. Define Expanded Frequency Sweep Ranges
    # Sweep through 4 values of plunge frequency from 10 to 25 rad/s
    w_z_range = np.linspace(10.0, 25.0, 4)  
    
    # Sweep through 5 values of pitch frequency
    w_theta_range = np.linspace(20.0, 50.0, 5)  

    # 4. Execute Frequency Sweep
    v_sim_data, v_nd_data = run_frequency_sweep(base_params, masses, w_z_range, w_theta_range)

    # 5. Plot Comparison in Subplots
    plot_frequency_sweep_results(w_theta_range, w_z_range, v_sim_data, v_nd_data)