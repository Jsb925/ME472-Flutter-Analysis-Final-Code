import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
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
    
def find_flutter_velocity(sim: Simulation, v_min: float = 10.0, v_max: float = 150.0, tol: float = 0.5, verbose: bool = False):
    """
    Uses binary search to efficiently find the exact flutter velocity boundary.
    
    Args:
        sim: The Simulation object.
        v_min: The lowest velocity to test (assumed stable).
        v_max: The highest velocity to test (assumed to flutter).
        tol: The search tolerance in m/s.
    """
    # 1. Verify the boundaries first
    if not sim.check_flutter(v_max, dt=0.02):
        return None
        
    if sim.check_flutter(v_min, dt=0.02):
        return v_min

    # 2. Perform the Binary Search
    while (v_max - v_min) > tol:
        v_mid = (v_min + v_max) / 2.0
        
        is_fluttering = sim.check_flutter(v_mid, dt=0.02)
        
        if is_fluttering:
            v_max = v_mid  # Flutter happens at or below this speed
        else:
            v_min = v_mid  # Flutter happens above this speed

    # 3. Return the midpoint of the final tight bound
    return (v_min + v_max) / 2.0


def build_uniform_point_masses(n_sections: int, m_extra: float, d_extra: float):
    return [SectionMassParams(m_extra=m_extra, d_extra=d_extra) for _ in range(n_sections)]


def sweep_flutter_velocity_vs_position(base_params: WingParams, mass_values: np.ndarray, position_values: np.ndarray,
                                       v_min: float = 10.0, v_max: float = 120.0, tol: float = 0.5):
    flutter_map = {}

    print("Starting flutter velocity sweep")

    for mass in mass_values:
        print(f"Mass {mass:.2f}: starting position sweep")
        flutter_speeds = []
        for position in position_values:
            print(f"  Testing position {position:.2f} m...", end=" ", flush=True)
            masses = build_uniform_point_masses(base_params.n_sections, mass, position)
            wing = AeroelasticWing(base_params, point_masses=masses)
            sim = Simulation(wing)
            flutter_velocity = find_flutter_velocity(sim, v_min=v_min, v_max=v_max, tol=tol)
            flutter_speeds.append(flutter_velocity)
            if flutter_velocity is None:
                print("no flutter detected")
            else:
                print(f"flutter speed = {flutter_velocity:.2f} m/s")
        flutter_map[mass] = flutter_speeds
        print(f"Mass {mass:.2f}: position sweep complete")

    print("Flutter velocity sweep complete")

    return flutter_map

# ==========================================
# 4. Main Execution
# ==========================================

if __name__ == "__main__":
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

    mass_values = np.arange(1.0, 8.0, 1.0)
    position_values = np.arange(0.0, -1, -0.1)
    flutter_map = sweep_flutter_velocity_vs_position(
        base_params,
        mass_values=mass_values,
        position_values=position_values,
        v_min=10.0,
        v_max=120.0,
        tol=0.5,
    )

    plt.figure(figsize=(10, 6))
    cmap = plt.get_cmap("viridis")
    for index, mass in enumerate(mass_values):
        color = cmap(index / max(len(mass_values) - 1, 1))
        plt.plot(position_values, flutter_map[mass], marker="o", linewidth=2, color=color, label=f"Mass = {mass:.0f}")

    plt.xlabel("Mass placement, d_extra [m]")
    plt.ylabel("Flutter speed [m/s]")
    plt.title("Flutter Speed vs Mass Placement")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title="m_extra")
    plt.tight_layout()
    plt.show()