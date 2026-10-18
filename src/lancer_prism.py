"""Lancer PRISM depuis Python et récupérer les résultats."""
import os
import re
import subprocess

PRISM = r"C:\Program Files\prism-4.11\bin\prism.bat"


def lancer(modele, proprietes, prop, constantes=None, prism=PRISM):
    """Vérifie la propriété n° prop ; renvoie la liste des résultats (un par valeur de constante)."""
    c = {"k_conduite": 1, "k_passe_courte": 1, "k_passe_longue": 1, "k_tir": 1}
    c.update(constantes or {})
    const = ",".join(f"{k}={v}" for k, v in c.items())
    cmd = [prism, os.path.abspath(modele), os.path.abspath(proprietes),
           "-prop", str(prop), "-const", const, "-explicit", "-epsilon", "1e-10"]
    sortie = subprocess.run(cmd, capture_output=True, text=True,
                            cwd=os.path.dirname(prism)).stdout   # lancé depuis le dossier bin de PRISM
    if "Error" in sortie:
        raise RuntimeError(sortie[sortie.index("Error"):])
    return [float(x) for x in re.findall(r"^Result: ([0-9.eE-]+)", sortie, re.M)]