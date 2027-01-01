""" Modelisation zero dimensionnelle d'un moteur cycle OTTO
    - Plage : compression - combustion - detente
    - La simulation commence a la fermeture des soupapes d'admission a -164 degres
    (juste au debut de la compression)
    - Elle se termine a la fin de la detente a 180 degres
    
    La modelisation est basé sur les equations du cours
    
    Auteur : Moumouni GO
"""

from matplotlib import pyplot as plt 
import numpy as np 
import math

# ============================================================= 
# Données relatives à la géometrie du moteur 
# ============================================================= 

L = 144.0*10**-3        # longueur de la bielle en [m] 
D = 81.01*10**-3        # diametre du cylindre en [m] 
R = 43.2*10**-3         # longueur de la manivelle  
S = 86.4*10**-3         # course du piston en [m] 
Rr = 11.1               # rapport de compression  
P1= 67490.0             # pression d'entréé en [Pa] (à calculer) 
T1 = 312                # température d'entrée en [K] (à calculer) 
TP = 373                # température paroie en [K] (à calculer) 
V1 = 0.0004833371606    # volume initial en [m3] (à calculer)  
VD = 0.000445328        # cylindrée en [m3]  (np.pi*D**2*R)/2 
N = 2500                # rotation du moteur en [RPM] 

# ============================================================= 
# ============================================================= 
# Données relatives à l'équation de WIEBE 
# ============================================================= 
tetaf_souppape = -164.0*np.pi/180 # angle de fermeture des soupapes d'admission   
TETAI = -10*np.pi/180             # angle du début de la combustion 
DELTETA = 40*np.pi/180            # durée de la combustion 
DTETA = (10**-2)*np.pi/180        # durée de la combustion 
AW = 2                            # premier parametre de Wiebe (a) 
MW = 1                            # second parametre de Wiebe (m) 
JMAX = 30200 

# ============================================================= 
# ============================================================= 
# Données relatives au carburant 
# ============================================================= 
PCI = 39249000                  # pouvoir calorifique inferieur 
CP = 1005
FCOR = 1.5267 
VAR = 89.25                     # volume d'air 
NC = 0.87                       # rendement de la combustion 
NCY = 4                         # nombre de cylindres 
AC = 12.98                      # rapport air combustible 

R_gaz = 287                     # J/Kg/K
# =============================

# Chaleur total en debut de compression
def Qtot_debut_compr():
    V_ivc = volume(tetaf_souppape)
    m_air = P1 * V_ivc / (R_gaz * T1)
    m_fuel = m_air / AC
    return NC * m_fuel * PCI

# Distance instantannee
def Position(theta):
    return R*np.cos(theta) - math.sqrt(L**2 - R**2*(np.sin(theta))**2)

def d_Position(theta):
    return -R*np.sin(theta) + ((R**2*np.sin(2*theta)) / (2*math.sqrt(L**2 - R**2*(np.sin(theta))**2)))

# Volume instantanee
def volume(theta):
    s = Position(theta)
    return (1/4)*(np.pi*D**2) * (L + R - s + (2*R)/(Rr-1))

def d_Volume(theta):
    ds = d_Position(theta)
    return - (1/4)*(np.pi*D**2) * ds

# Superficie
def Superficie(theta):
    s = Position(theta)
    return (np.pi*D)*((D/2) + L + R - s + (2*R)/(Rr-1))

# Fonction de Wiebe
def wiebe(theta, a, m):
    if theta < TETAI:
        return 0.0
    if theta > TETAI + DELTETA:
        return 1.0
    
    return 1 - np.exp(-a*((theta - TETAI)/DELTETA)**(m+1))

def d_wiebe(theta, a, m):
    if theta < TETAI or theta > TETAI + DELTETA:
        return 0.0
    
    cst = a*((m+1)/DELTETA)*((theta - TETAI)/DELTETA)**m
    return cst*np.exp(-a*((theta - TETAI)/DELTETA)**(m+1))

# COEFFICIENT DE TRANSFERT DE CHALEUR
def h_theta(theta, P, T):
    if (P <= 0) or (T <= 0) or np.isnan(P) or np.isnan(T):
        return 0.0
    
    # vitesse piston
    vp = 2 * S * (N/60)
    # vitesse gaz
    vg = 2.28 * vp + 0.00324 * (P - P1) * (VD * T1) / (P1 * V1)
    # fonction h(θ)
    h = 0.013 * (D **(-0.2)) * (P ** 0.8) * (T **(-0.53)) * (vg ** 0.8)

    return h

# Variation de la Perte de chaleur
def d_Qperdue(theta, P, T):
    A = Superficie(theta)
    H = h_theta(theta, P, T)
    return (H*A*(T - TP)) / (2*np.pi*N/60)

# Variation de la Temperature
def d_Temperature(theta, T, P, a, m):
    V = volume(theta)
    dv = d_Volume(theta)
    dx = d_wiebe(theta, a, m)
    dQp = d_Qperdue(theta, P, T)
    Qtot = Qtot_debut_compr()
    return ((R_gaz*T)/(CP-R_gaz))*((1/(P*V))*(Qtot*dx - FCOR*dQp) - (1/V)*dv)

# Variation de la pression
def d_Pression(theta, P, T, a, m):
    V = volume(theta)
    dv = d_Volume(theta)
    dx = d_wiebe(theta, a, m)
    dQp = d_Qperdue(theta, P, T)
    Qtot = Qtot_debut_compr()
    return (1/(V*(CP-R_gaz)))*(R_gaz*(Qtot*dx - FCOR*dQp) - P*CP*dv)

# Variation de la chaleur absorbee
def d_Qabsorbe(theta, P, T, a, m):
    V = volume(theta)
    dv = d_Volume(theta)
    dP = d_Pression(theta, P, T, a, m)
    return V*((CP/R_gaz) - 1)*dP + (P*CP*dv)/R_gaz

# Systeme d'EDO global
def system(theta, U, a, m):
    Qp, T, P, Qa = U
    
    dQp = d_Qperdue(theta, P, T)
    dT = d_Temperature(theta, T, P, a, m)
    dP = d_Pression(theta, P, T, a, m)
    dQa = d_Qabsorbe(theta, P, T, a, m)
    
    return np.array([dQp, dT, dP, dQa], dtype=float)
    
# Fonction de RUNGE KUTTA d'ordre 4
def Integrate_RK4(U0, a, m):
    U_RK4 = np.array(U0, dtype = float)
    theta0 = tetaf_souppape
    theta=float(theta0)
    theta_end = np.pi
    T_RungeK = [U_RK4[1]]
    P_RungeK = [U_RK4[2]]
    
    theta_vals = [theta]
    while theta < theta_end :
        
        h_step = min(DTETA, theta_end - theta)
        
        k1 = system(theta, U_RK4, a, m)
        k2 = system(theta + 0.5*h_step, U_RK4 + 0.5*h_step*k1, a, m)
        k3 = system(theta + 0.5*h_step, U_RK4 + 0.5*h_step*k2, a, m)
        k4 = system(theta + h_step,     U_RK4 + h_step*k3, a, m)
        
        U_RK4 += (h_step/6)*(k1 + 2*k2 + 2*k3 + k4)
        
        theta += h_step
        T_RungeK.append(U_RK4[1])
        P_RungeK.append(U_RK4[2])
        theta_vals.append(theta)
        
    return np.array(theta_vals), np.array(T_RungeK), np.array(P_RungeK)

U0 = [0, T1, P1, 0]
theta, T, P = Integrate_RK4(U0, AW, MW)

# a = 2 fixe et m variable
theta, Tm2, Pm2 = Integrate_RK4(U0, AW, 2)
theta, Tm3, Pm3 = Integrate_RK4(U0, AW, 3)
theta, Tm4, Pm4 = Integrate_RK4(U0, AW, 4)
theta, Tm5, Pm5 = Integrate_RK4(U0, AW, 5)

# m = 1 fixe et a variable
theta, Ta3, Pa3 = Integrate_RK4(U0, 3, MW)
theta, Ta4, Pa4 = Integrate_RK4(U0, 4, MW)
theta, Ta5, Pa5 = Integrate_RK4(U0, 5, MW)
theta, Ta6, Pa6 = Integrate_RK4(U0, 6, MW)

theta_deg = theta*180/np.pi

Tmin = np.min(T)
Tmax = np.max(T)
Pmin = np.min(P)
Pmax = np.max(P)

# Trcé de la temperature et de la pression
plt.figure(figsize=(20, 20))

plt.subplot(2, 2, 1)
plt.plot(theta_deg, T, 'r', label = "Temperature")

plt.axhline(Tmin, color='red', linestyle='--', label=f"Tmin = {Tmin:.0f} K")
plt.axhline(Tmax, color='green', linestyle='--', label=f"Tmax = {Tmax:.0f} K")

plt.scatter(theta_deg[np.argmin(T)], Tmin, color='red')
plt.scatter(theta_deg[np.argmax(T)], Tmax, color='green')

plt.xlabel("Angle du villebrequin (en degrés)")
plt.ylabel("Temperature (K)")
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(theta_deg, P, 'b', label = "Pression")

plt.axhline(Pmin, color='red', linestyle='--', label=f"Pmin = {Pmin:.0f} Pa")
plt.axhline(Pmax, color='green', linestyle='--', label=f"Pmax = {Pmax:.0f} Pa")

plt.scatter(theta_deg[np.argmin(P)], Pmin, color='red')
plt.scatter(theta_deg[np.argmax(P)], Pmax, color='green')

plt.xlabel("Angle du villebrequin")
plt.ylabel("Pression (Pa)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Tracé de la pression pour m = 1
plt.figure(figsize=(20, 15))

plt.plot(theta_deg, Pa3, 'r', label = "a = 3")
plt.plot(theta_deg, Pa4, 'b', label = "a = 4")
plt.plot(theta_deg, Pa5, 'g', label = "a = 5")
plt.plot(theta_deg, Pa6, 'k', label = "a = 6")

plt.xlabel("Angle du villebrequin")
plt.ylabel("Pression (Pa)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Tracé de la pression pour a = 2
plt.figure(figsize=(20, 15))

plt.plot(theta_deg, Pm2, 'r', label = "m = 2")
plt.plot(theta_deg, Pm3, 'b', label = "m = 3")
plt.plot(theta_deg, Pm4, 'g', label = "m = 4")
plt.plot(theta_deg, Pm5, 'k', label = "m= 5")

plt.xlabel("Angle du villebrequin")
plt.ylabel("Pression (Pa)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Diagrame P-V
V = []
for elt in theta:
    v = volume(elt)
    V.append(v)

plt.figure(figsize = (20, 15))
plt.plot(V, P, 'b', label = "P-V")
plt.xlabel("Voulume d'air (m^3)")
plt.ylabel("Pression (Pa)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()