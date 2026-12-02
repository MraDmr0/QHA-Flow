import os
import csv
import glob
import xml.etree.ElementTree as ET
import numpy as np

T_different = [0.0, 812.5]
Nboot       = 1000

def FindTFolders(path):

    T_list  = sorted(glob.glob(f"{path}/T_*"))
    
    temps   = []
    for T_path in T_list:
        T   = float(os.path.basename(T_path).split("_")[1])
        temps.append(T)

    temps  = np.array(temps)
    idx    = np.abs(temps).argsort()
    temps  = temps[idx]
    T_list = [T_list[i] for i in idx]
    return T_list, temps


def GetZFSTensor(filein):
    """Tensore (simmetrizzato) e D, E come scritti nell'XML (solo per confronto)."""

    root     = ET.parse(filein).getroot()
    D_xml    = float(root.find("D").text.split("+")[0])
    E_xml    = float(root.find("E").text.split("+")[0])

    D_tensor = root.find("DTensor").text
    D_tensor = D_tensor.replace("[", "").replace("]", "").replace("\n", " ")
    D_tensor = np.fromstring(D_tensor, sep=" ").reshape(3, 3)

    return 0.5 * (D_tensor + D_tensor.T), D_xml


def ExtractZFSEnsemble(T_path):

    T        = float(os.path.basename(T_path).split("_")[1])
    ens_path = os.path.join(T_path, "ZFS_NQE/10_pop_mean/ensemble_1")
    

    zfs_list = [x for x in glob.glob(f"{ens_path}/zfs_*") if os.path.basename(x).split("_")[-1].isdigit()]
    zfs_list = sorted(zfs_list, key=lambda x: int(os.path.basename(x).split("_")[-1]))

    d_scalar_list = []
    d_tensor_list = []

    for zfs_path in zfs_list:
        if not os.path.isdir(zfs_path):
            continue
        if T in T_different:
            path = os.path.join(zfs_path,"zfs.xml")
        else:
            path = os.path.join(zfs_path,"zfs.xml")
        
        d_tensor, d_scalar = GetZFSTensor(path)
        d_scalar_list.append(d_scalar)
        d_tensor_list.append(d_tensor)

    return np.array(d_tensor_list), np.array(d_scalar_list)


def ToPairs(d_tensor_list):
    """(N,3,3) -> (N/2, 2, 3, 3): le configurazioni consecutive (2j, 2j+1) sono una coppia +q, -q."""
 
    N = len(d_tensor_list)
    if N % 2:
        raise ValueError(f"numero dispari di configurazioni ({N}): le coppie non sono complete")
    return d_tensor_list.reshape(N // 2, 2, 3, 3)

def MeanTensorDE(d_mean):
    """D, E del tensore medio (traccia tolta) e il suo asse z."""
 
    ev, evc = np.linalg.eigh(d_mean)
    #ev      = ev - ev.mean()
    iz      = np.argmax(np.abs(ev))
    oth     = [m for m in range(3) if m != iz]
    D       = 1.5 * ev[iz]
    E       = 0.5 * abs(ev[oth[0]] - ev[oth[1]])
    return D, E, ev, evc, iz

def Estimates(pairs):
    """Tutte le quantita' per un (sotto)insieme di coppie."""
 
    D_bar, E_bar, *_ = MeanTensorDE(pairs.mean(axis=(0, 1)))

    return np.array([D_bar, E_bar])

def BootstrapPairs(pairs, Nboot=1000):
    """Errori ricampionando le COPPIE."""
 
    N   = len(pairs)
    out = np.empty((Nboot, 2))
    for b in range(Nboot):
        idx    = np.random.randint(0, high=N, size=N, dtype=int)
        out[b] = Estimates(pairs[idx])
    return out.std(axis=0, ddof=1)

def WriteResults(T_path, names, vals, errs):
 
    ens_path = os.path.join(T_path, "ZFS_NQE/10_pop_mean/ensemble_1")
    with open(os.path.join(ens_path, "MeanD.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Statistic", "Value", "Error"])
        for n, v, e in zip(names, vals, errs):
            w.writerow([n, v, e])


def DE_from_eigs(ev, iz):
    """D = 3/2 lambda_z, E = |lambda_a - lambda_b|/2 (autovalori a traccia nulla)."""

    k      = np.arange(len(ev))
    others = np.array([[m for m in range(3) if m != z] for z in iz])
    D      = 1.5 * ev[k, iz]
    E      = 0.5 * np.abs(ev[k, others[:, 0]] - ev[k, others[:, 1]])
    return D, E

def TrackedDE(tensors, ez_ref):
    """D, E per configurazione con asse z = autovettore di overlap massimo con ez_ref.
    Restituisce anche D con il criterio |autovalore| massimo, per confronto."""

    flat    = tensors.reshape(-1, 3, 3)
    ev, evc = np.linalg.eigh(flat)
    ev      = ev - ev.mean(axis=1, keepdims=True)

    iz_trk  = np.argmax(np.abs(np.einsum('kai,a->ki', evc, ez_ref)), axis=1)
    iz_lab  = np.argmax(np.abs(ev), axis=1)

    D_trk, E_trk = DE_from_eigs(ev, iz_trk)
    D_lab, _     = DE_from_eigs(ev, iz_lab)

    shape = tensors.shape[:2]
    return D_trk.reshape(shape), E_trk.reshape(shape), D_lab.reshape(shape), (iz_trk != iz_lab).sum()

def main():
    root          = os.getcwd()
    T_list, temps = FindTFolders(root)                      
    Nt = len(temps)

    names = ["D(Dbar) (MHz)", "E(Dbar) (MHz)"]

    vals  = np.zeros((Nt, 2))
    errs  = np.zeros((Nt, 2))

    for t in range(Nt):
        T         =  temps[t]
        T_path    = T_list[t]

        d_tensor_list, d_scalar_list = ExtractZFSEnsemble(T_path)
        pairs = ToPairs(d_tensor_list)
        D, E, _, evc, iz   = MeanTensorDE(pairs.mean(axis=(0, 1)))
        
        vals[t] = Estimates(pairs)
        errs[t] = BootstrapPairs(pairs)
        ez = evc[:,iz]
        D_trk, E_trk, D_lab, nsw = TrackedDE(pairs, ez)
        print(np.mean(D_trk))

    print()
    print(f"{'T':>8}" + "".join(f" {h:>11} {'err':>8}" for h in ["D(Dbar)", "E(Dbar)"]))
    for t in range(Nt):
        print(f"{temps[t]:8.1f}" + "".join(f" {v:11.4f} {e:8.4f}" for v, e in zip(vals[t], errs[t])))
    print(repr(temps))
    print(repr(vals[:,0]))
    print(repr(errs[:,0]))

    print(repr(vals[:,1]))

    print(repr(errs[:,1]))


    WriteResults(T_path, names, vals, errs)




if __name__ == "__main__":
    main()