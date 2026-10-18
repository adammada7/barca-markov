"""Étape 7 : exporter le modèle vers PRISM et faire l'analyse de sensibilité."""
from decimal import Decimal
import numpy as np
from markov import N, BUT, PERTE
from mdp import ACTIONS, K

DEBUT = N + 2                       # état fictif « début de possession » (194)
CONSTANTES = ["k_conduite", "k_passe_courte", "k_passe_longue", "k_tir"]


def distribution_depart(a):
    """Probabilité qu'une possession commence dans chaque zone."""
    depart = a.groupby([a.match_id, a.possession]).zone.first()
    return np.bincount(depart, minlength=N) / len(depart)


def modifier_competence(P, action, k):
    """Version Python de la sensibilité : multiplie P(perte) (ou P(but) pour le tir) par k."""
    P2 = P.copy()
    cible = BUT if action == 3 else PERTE
    p = P[:, action, cible]
    nouveau = np.clip(p * k, 0, 1)
    autres = np.where(p < 1, (1 - nouveau) / np.maximum(1 - p, 1e-12), 0)
    P2[:, action, :] = P[:, action, :] * autres[:, None]
    P2[:, action, cible] = nouveau
    return P2


def somme_un(valeurs):
    """Écrit des probabilités en texte (10 décimales) dont la somme vaut EXACTEMENT 1.

    PRISM vérifie que chaque distribution somme à 1 : les arrondis ne suffisent pas.
    On arrondit toutes les valeurs, sauf la plus grande, qui reçoit le reste exact.
    """
    textes = [f"{v:.10f}" for v in valeurs]
    i_max = int(np.argmax(valeurs))
    reste = Decimal(1) - sum(Decimal(t) for j, t in enumerate(textes) if j != i_max)
    textes[i_max] = str(reste)
    return textes


def _branche(probas, action, seuil):
    """Écrit la partie droite d'une commande : p1:(s'=t1)&(a'=0) + ..."""
    cible = BUT if action == 3 else PERTE
    k = CONSTANTES[action]
    p_c = probas[cible]
    pc = f"{p_c:.10f}"
    termes = [f"{pc}*{k}:(s'={cible})&(a'=0)"]
    autres = [t for t, p in enumerate(probas) if p >= seuil and t != cible]
    parts = somme_un([probas[t] / (1 - p_c) for t in autres])   # parts des autres issues, somme = 1
    for t, part in zip(autres, parts):
        termes.append(f"{part}*(1-{pc}*{k}):(s'={t})&(a'=0)")
    return " + ".join(termes)


def ecrire_modele(chemin, P, pi, dispo, depart, type_modele="dtmc", seuil=1e-7):
    """Écrit le modèle PRISM. dtmc = politique observée ; mdp = choix libres (actions disponibles)."""
    # on retire les probabilités minuscules et on renormalise, pour garder un fichier lisible
    Pr = np.where(P >= seuil, P, 0)
    Pr = Pr / np.maximum(Pr.sum(axis=2, keepdims=True), 1e-12)
    L = [type_modele, ""]
    for c in CONSTANTES:
        L.append(f"const double {c};          // compétence (1 = niveau réel), fixée au lancement avec -const")
    L += ["", "module barca",
          f"  s : [0..{DEBUT}] init {DEBUT};   // zone (0-191), but (192), perte (193), début (194)",
          f"  a : [0..{K}] init 0;             // 0 = choisir une action, 1-4 = action choisie", ""]
    # début de possession : tirage de la zone de départ
    zones_dep = [z for z in range(N) if depart[z] > 0]
    d = [f"{p}:(s'={z})" for z, p in zip(zones_dep, somme_un(depart[zones_dep]))]
    L.append(f"  [] s={DEBUT} -> " + " + ".join(d) + ";")
    for z in range(N):
        possibles = [i for i in range(K) if (pi[z, i] > 0 if type_modele == "dtmc" else dispo[z, i])]
        if not possibles:
            L.append(f"  [] s={z} & a=0 -> (s'={PERTE});")
            continue
        if type_modele == "dtmc":
            parts = somme_un(pi[z, possibles] / pi[z, possibles].sum())
            L.append(f"  [] s={z} & a=0 -> " + " + ".join(f"{p}:(a'={i + 1})" for i, p in zip(possibles, parts)) + ";")
        else:
            for i in possibles:
                L.append(f"  [{ACTIONS[i]}] s={z} & a=0 -> (a'={i + 1});")
        for i in possibles:
            L.append(f"  [] s={z} & a={i + 1} -> " + _branche(Pr[z, i], i, seuil) + ";")
    L += [f"  [] s={BUT} -> true;", f"  [] s={PERTE} -> true;", "endmodule", "",
          f'label "but" = s={BUT};', f'label "perte" = s={PERTE};', f'label "fin" = s={BUT} | s={PERTE};', "",
          "// récompense : 1 par action jouée (pour compter la longueur des possessions)",
          'rewards "actions"', "  a>0 : 1;", "endrewards"]
    with open(chemin, "w") as f:
        f.write("\n".join(L) + "\n")