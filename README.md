# Barça Markov

Modelling FC Barcelona's possession play as an **absorbing Markov chain** and a **Markov decision process (MDP)**, with formal verification in **PRISM**. Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data) (La Liga, 2004/05 to 2020/21).

![Value of each zone for Barça, 2015/16](figures/xt_barca_1516.png)

## Questions

- Where does Barça's advantage over the rest of La Liga come from: moving the ball up the pitch, or finishing?
- How did Barça's possession game change from Rijkaard to Guardiola to Koeman?
- Which decisions or skills would bring the most goals?

## Method

1. **States.** The pitch is split into a 16 × 12 grid (192 zones), plus two absorbing states: *goal* and *loss of possession*. Passes, carries and open-play shots during Barça possessions are kept (2015/16: 44,699 actions, 3,323 possessions).
2. **Absorbing Markov chain.** Transition probabilities are estimated by maximum likelihood. The value of a zone, i.e. the probability that the possession ends in a goal, is V = (I − Q)<sup>−1</sup> R<sub>goal</sub>. The mean predicted value at the start of possessions (2.80 %) matches the observed goal rate.
3. **Comparison with La Liga** (Dirichlet smoothing) and **across eras** (bootstrap over matches, 95 % confidence intervals).
4. **MDP.** Actions available in each zone (short pass, long pass, carry, shot), optimal policy and counterfactuals ("what if Barça shot 10 % more often in the box?").
5. **Model checking with PRISM 4.8.** Cross-validation against Python (agreement within 10<sup>−6</sup>) and sensitivity analysis on each skill.

## Main results

- **The advantage is in ball progression, not finishing.** Barça's goal rate per possession is about twice the league average (2.8 % vs 1.35 %). Barça loses the ball on 7.6 % of actions against 11.6 % for La Liga.
- **Eras.** Ball losses dropped from 9–10 % per action under Rijkaard to about 6.5 % from 2010/11 onwards. Under Koeman, possessions are the longest and safest, but the goal rate is among the lowest: sterile possession.
- **Decline after 2017** comes from shot quality and finishing (shot conversion: 17.6 % in 2015/16 vs 13.9 % in 2020/21), not from build-up or decision-making.
- **Shooting more:** +10 % shots in the box would give +4.5 % goals in 2015/16 (95 % CI [+3.7; +4.9]).
- **Sensitivity (PRISM):** for the same effort, better short-pass reliability brings almost twice as many goals as better shot conversion. Three quarters of that gain comes from the attacking third.

![Barça vs La Liga](figures/barca_vs_liga.png)

## Repository

| Folder | Content |
|---|---|
| `notebooks/` | 01 exploration → 02 sequences → 03 Markov chain → 04 La Liga → 05 eras → 06 MDP → 07 PRISM |
| `src/` | Reusable code: possessions, Markov chain, league comparison, eras, MDP, PRISM export |
| `prism/` | PRISM properties |
| `figures/` | Figures used in the analysis |
| `notes_methode.md` | Detailed method notes and all numerical results (in French) |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Data is downloaded from StatsBomb Open Data with `statsbombpy`. The PRISM part needs [PRISM](https://www.prismmodelchecker.org/) installed.

## References

- StatsBomb Open Data.
- K. Singh, *Introducing Expected Threat (xT)*, 2019.
- M. Van Roy et al., *Leaving Goals on the Pitch: Evaluating Decision Making in Soccer*, and team MDPs with PRISM model checking (JAIR 2023).
