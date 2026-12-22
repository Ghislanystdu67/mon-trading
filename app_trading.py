config_horizon = {
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 1.15},
    "5m (scalp XTB)": {
        "periode": "5d",
        "intervalle": "5m",
        "mult_stop": 1.00,
    },
    "15m (rapide)": {"periode": "10d", "intervalle": "15m", "mult_stop": 1.05},
    "1d (journalier)": {"periode": "1y", "intervalle": "1d", "mult_stop": 1.25},
}

config_chiffres_rapides = {
    "1m (vérifié)": {"periode": "1d", "intervalle": "1m"},
    "5m (vérifié)": {"periode": "5d", "intervalle": "5m"},
}

dt_paris_init = maintenant_paris()
est_we_init = est_weekend_paris(dt_paris_init)
actif_defaut_init = actif_par_defaut_selon_jour(dt_paris_init)

st.sidebar.header("1. BTC, Or & Pétrole")
liste_brute = st.sidebar.text_area(
    "Actifs suivis (BTC, Or, Pétrole)",
    value="BTC-USD, GC=F, BZ=F",
    height=68,
)
tickers_saisis = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers_saisis:
  tickers_saisis = ["BTC-USD", "GC=F", "BZ=F"]

tickers = sorted(
    tickers_saisis,
    key=lambda x: (0 if x == actif_defaut_init else 1, tickers_saisis.index(x)),
)

periode_courante = "weekend" if est_we_init else "semaine"
if (
    st.session_state.get("periode_jour_precedente") != periode_courante
    or st.session_state.get("actif_affiche") not in tickers
):
  st.session_state["periode_jour_precedente"] = periode_courante
  st.session_state["actif_affiche"] = (
      actif_defaut_init if actif_defaut_init in tickers else tickers[0]
  )

actif_cible = st.sidebar.selectbox(
    "Actif affiché (auto: Or semaine / BTC week-end)",
    options=tickers,
    key="actif_affiche",
)

mode_lecture_journee = st.sidebar.selectbox(
    "Lecture Journée (1d) vs À l'heure",
    options=[
        "Option B : Côte à côte (Journée 1d + À l'heure)",
        "Option A : Journée (1d) filtre le sens à l'heure",
    ],
    index=0,
)

horizon_choix = st.sidebar.selectbox(
    "Bougies graphique ('à l'heure' / 5m)",
    options=[
        "1h (moyen)",
        "5m (scalp XTB)",
        "15m (rapide)",
        "1d (journalier)",
    ],
    index=0,
)
cfg = config_horizon[horizon_choix]
mode_scalp_5m = cfg["intervalle"] == "5m"

chiffres_choix = st.sidebar.selectbox(
    "Bougies chiffres (1m / 5m)",
    options=["1m (vérifié)", "5m (vérifié)"],
    index=0,
)
cfg_rapide = config_chiffres_rapides[chiffres_choix]

contexte_catalyseur = st.sidebar.selectbox(
    "Contexte marché (BTC / Or / Pétrole)",
    options=[
        "Neutre (lecture graphique pure)",
        "Impulsion / catalyseur favorable",
        "Pression / catalyseur défavorable",
        "Compression / figure fragile (prudence)",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("📸 Lecture de capture (XTB / TradingView)")
capture_graph = st.sidebar.file_uploader(
    "Dépose une image de graphique (optionnel)",
    type=["png", "jpg", "jpeg", "webp"],
    key="capture_graph_xtb",
)
info_capture = analyser_capture_locale(capture_graph)
if info_capture is not None:
  st.sidebar.image(
      capture_graph,
      caption=info_capture["resume"],
      use_container_width=True,
  )

df_rapide_apercu = charger_donnees(
    actif_cible, cfg_rapide["periode"], cfg_rapide["intervalle"], min_lignes=20
)
if df_rapide_apercu is None or df_rapide_apercu.empty:
  df_rapide_apercu = charger_donnees(actif_cible, "5d", "5m", min_lignes=20)

prix_brut_repere = (
    float(df_rapide_apercu["Close"].iloc[-1])
    if df_rapide_apercu is not None and not df_rapide_apercu.empty
    else 0.0
)
ecart_actuel = float(st.session_state.ecarts_reperes.get(actif_cible, 0.0))

cle_input_repere = f"repere_val_{actif_cible}"
cle_actif_repere = "repere_actif_courant"
if (
    st.session_state.get(cle_actif_repere) != actif_cible
    or cle_input_repere not in st.session_state
):
  st.session_state[cle_actif_repere] = actif_cible
  st.session_state[cle_input_repere] = float(
      round(prix_brut_repere + ecart_actuel, 4) if prix_brut_repere > 0 else 0.0
  )

mode_flux_repere = (
    f"Calé XTB ({ecart_actuel:+.4f})"
    if ecart_actuel != 0.0
    else "Yahoo Finance brut (décalé)"
)
st.sidebar.caption(
    f"Flux : {mode_flux_repere} | Brut : {formater_prix(prix_brut_repere)}"
)

prix_repere_saisi = st.sidebar.number_input(
    "Prix repère manuel (XTB — 0 = auto)",
    min_value=0.0,
    step=0.1 if prix_brut_repere >= 100 else 0.01,
    format="%.4f",
    key=cle_input_repere,
)

col_r1, col_r2 = st.sidebar.columns(2)
if col_r1.button("Caler repère"):
  if prix_repere_saisi > 0 and prix_brut_repere > 0:
    st.session_state.ecarts_reperes[actif_cible] = float(
        prix_repere_saisi - prix_brut_repere
    )
    for k in [
        k for k in st.session_state.plans_actifs if k.startswith(f"{actif_cible}|")
    ]:
      st.session_state.plans_actifs.pop(k, None)
    st.session_state.dernier_calcul_actif.pop(actif_cible, None)
    st.rerun()
if col_r2.button("Reset repère"):
  st.session_state.ecarts_reperes.pop(actif_cible, None)
  st.session_state[cle_input_repere] = float(
      round(prix_brut_repere, 4) if prix_brut_repere > 0 else 0.0
  )
  for k in [
      k for k in st.session_state.plans_actifs if k.startswith(f"{actif_cible}|")
  ]:
    st.session_state.plans_actifs.pop(k, None)
  st.session_state.dernier_calcul_actif.pop(actif_cible, None)
  st.rerun()

spread_points = st.sidebar.number_input(
    "Spread estimé (unités / points)",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    step=1.0 if categorie_actif(actif_cible) == "crypto" else 0.1,
    format="%.2f",
    key=f"spread_{actif_cible}",
)

afficher_zones_smc = st.sidebar.checkbox(
    "Afficher zones TradingView (OB / CRT / $$$ / Fib)", value=True
)
afficher_essais_graph = st.sidebar.checkbox(
    "Afficher les essais backtest sur le graphique", value=True
)
bloquer_si_ferme = st.sidebar.checkbox(
    "Alerter automatiquement quand le marché est fermé", value=True
)
filtre_rsi_tendance = st.sidebar.checkbox(
    "Exiger RSI (14) + Tendance alignés", value=False
)
verrou_3_bougies = st.sidebar.checkbox(
    "Suivi réactif sur structure & bougies actuelles", value=True
)
simuler_3_3 = st.sidebar.checkbox(
    "Test rapide : afficher 3/3 bougies validées", value=False
)

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=1.0, step=0.5
)
st.sidebar.caption(
    "Règle : ne jamais risquer plus que la perte prévue (1 % du capital ="
    " 20 € sur 2 000 €). Au-delà, la taille est plafonnée automatiquement."
)

st.sidebar.header("3. Flux direct & Zoom")
vitesse_sec = st.sidebar.selectbox(
    "Vitesse des chiffres (direct)",
    options=[2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: (
        "Pause manuelle (zoom libre)"
        if x == 0.0
        else f"Chiffres direct : toutes les {x:g} sec"
    ),
    index=0,
)

col_z1, col_z2 = st.sidebar.columns(2)
if col_z1.button("🔍 Figer graphique"):
  st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
  st.rerun()
if col_z2.button("Actualiser"):
  st.cache_data.clear()
  st.session_state.backtest_cache.clear()
  st.session_state.dernier_calcul_actif.clear()
  st.session_state.setdefault("cache_frequences_histo", {}).clear()
  st.session_state.setdefault("cache_tick_rapide", {}).clear()
  st.rerun()


def analyser_journee_1d(symbole: str, offset_repere: float) -> dict:
  df_1d = charger_donnees(symbole, "1y", "1d", min_lignes=25)
  if df_1d is None or df_1d.empty:
    return {
        "dispo": False,
        "biais_jour": None,
        "sens_txt": "Journée non disponible",
        "structure": "—",
        "phase": "—",
        "evenement": "—",
    }

  df_j = df_1d.copy()
  if offset_repere != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      if col in df_j.columns:
        df_j[col] = df_j[col] + offset_repere

  prix_j = float(df_j["Close"].iloc[-1])
  atr_j_s = AverageTrueRange(
      high=df_j["High"],
      low=df_j["Low"],
      close=df_j["Close"],
      window=min(14, len(df_j)),
  ).average_true_range()
  atr_j = (
      float(atr_j_s.iloc[-1])
      if pd.notna(atr_j_s.iloc[-1]) and atr_j_s.iloc[-1] > 0
      else prix_j * 0.02
  )

  smc_j = analyser_structure_smc(df_j, atr_j, prix_j)
  biais_j = smc_j["biais_structure"]
  if biais_j is True:
    sens_txt = "HAUSSIER (direction probable : vers le haut / BSL)"
  elif biais_j is False:
    sens_txt = "BAISSIER (direction probable : vers le bas / SSL)"
  else:
    sens_txt = "RANGE / NEUTRE (attendre sortie de bornes)"

  return {
      "dispo": True,
      "biais_jour": biais_j,
      "sens_txt": sens_txt,
      "structure": smc_j["structure_label"],
      "phase": smc_j["phase_cycle"],
      "evenement": smc_j["evenement_smc"],
  }


def analyser_hierarchie_ut(symbole: str, offset_repere: float) -> dict:
  """Hiérarchie 1h + 5m (signal principal), 1d (contexte), 1m (déclencheur)."""
  res = {"1d": None, "1h": None, "5m": None, "1m": None, "aligne_1h_5m": False}
  for ut, per in [("1d", "1y"), ("1h", "1mo"), ("5m", "5d"), ("1m", "1d")]:
    df_u = charger_donnees(symbole, per, ut, min_lignes=20)
    if df_u is None or df_u.empty:
      continue
    df_c = df_u.copy()
    if offset_repere != 0.0:
      for col in ("Open", "High", "Low", "Close"):
        if col in df_c.columns:
          df_c[col] = df_c[col] + offset_repere
    p_u = float(df_c["Close"].iloc[-1])
    atr_u_s = AverageTrueRange(
        high=df_c["High"],
        low=df_c["Low"],
        close=df_c["Close"],
        window=min(14, len(df_c)),
    ).average_true_range()
    atr_u = (
        float(atr_u_s.iloc[-1])
        if pd.notna(atr_u_s.iloc[-1]) and atr_u_s.iloc[-1] > 0
        else p_u * 0.01
    )
    smc_u = analyser_structure_smc(df_c, atr_u, p_u)
    choch_u = detecter_choch_6_types(df_c, atr_u, p_u)
    res[ut] = {
        "biais": smc_u["biais_structure"],
        "choch": choch_u["type_choch"],
        "majeur": choch_u["majeur"],
    }
  b1h = (res["1h"] or {}).get("biais")
  b5m = (res["5m"] or {}).get("biais")
  res["aligne_1h_5m"] = bool(b1h is not None and b5m is not None and b1h == b5m)
  return res


def calculer_actif_auto(
    symbole: str, spread_val: float, contexte_txt: str, mode_journee: str
) -> dict | None:
  df_graph = charger_donnees(
      symbole, cfg["periode"], cfg["intervalle"], min_lignes=20
  )
  if df_graph is None or df_graph.empty:
    return None

  df_calc = charger_donnees(
      symbole,
      cfg_rapide["periode"],
      cfg_rapide["intervalle"],
      min_lignes=20,
  )
  source_chiffres_txt = cfg_rapide["intervalle"]
  if df_calc is None or df_calc.empty:
    df_calc = charger_donnees(symbole, "5d", "5m", min_lignes=20)
    source_chiffres_txt = "5m"
  if df_calc is None or df_calc.empty:
    df_calc = df_graph
    source_chiffres_txt = cfg["intervalle"]

  offset_repere = float(st.session_state.ecarts_reperes.get(symbole, 0.0))
  journee_info = analyser_journee_1d(symbole, offset_repere)
  hierarchie = analyser_hierarchie_ut(symbole, offset_repere)

  df_graph_out = df_graph.copy()
  df_calc_out = df_calc.copy()
  if offset_repere != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      if col in df_graph_out.columns:
        df_graph_out[col] = df_graph_out[col] + offset_repere
      if col in df_calc_out.columns:
        df_calc_out[col] = df_calc_out[col] + offset_repere

  close_g = df_graph_out["Close"]
  high_g = df_graph_out["High"]
  low_g = df_graph_out["Low"]

  df_graph_out["EMA_21"] = EMAIndicator(
      close=close_g, window=min(21, len(df_graph_out))
  ).ema_indicator()
  df_graph_out["EMA_50"] = EMAIndicator(
      close=close_g, window=min(50, len(df_graph_out))
  ).ema_indicator()
  df_graph_out["RSI_14"] = RSIIndicator(
      close=close_g, window=min(14, len(df_graph_out))
  ).rsi()
  df_graph_out["VWAP"] = calculer_vwap_serie(df_graph_out, fenetre=24)

  atr_g_s = AverageTrueRange(
      high=high_g,
      low=low_g,
      close=close_g,
      window=min(14, len(df_graph_out)),
  ).average_true_range()

  prix_v = float(df_calc_out["Close"].iloc[-1])
  prix_g = float(close_g.iloc[-1])
  prix_brut_v = prix_v - offset_repere
  atr_g = (
      float(atr_g_s.iloc[-1])
      if pd.notna(atr_g_s.iloc[-1]) and atr_g_s.iloc[-1] > 0
      else prix_g * 0.012
  )

  df_1h_ref = charger_donnees(symbole, "1mo", "1h", min_lignes=20)
  if df_1h_ref is not None and not df_1h_ref.empty:
    df_1h_out = df_1h_ref.copy()
    if offset_repere != 0.0:
      for col in ("Open", "High", "Low", "Close"):
        if col in df_1h_out.columns:
          df_1h_out[col] = df_1h_out[col] + offset_repere
    atr_1h_s = AverageTrueRange(
        high=df_1h_out["High"],
        low=df_1h_out["Low"],
        close=df_1h_out["Close"],
        window=min(14, len(df_1h_out)),
    ).average_true_range()
    atr_1h = (
        float(atr_1h_s.iloc[-1])
        if pd.notna(atr_1h_s.iloc[-1]) and atr_1h_s.iloc[-1] > 0
        else atr_g
    )
    liq_1h = calculer_liquidite_et_structure(
        df_1h_out, float(df_1h_out["Close"].iloc[-1]), atr_1h
    )
  else:
    atr_1h = atr_g
    liq_1h = None

  visuel_info = estimer_biais_visuel_graphique(df_graph_out, atr_1h)

  cle_prix_brut = f"prix_brut_{symbole}"
  cle_maj_prix = f"maj_prix_{symbole}"
  prix_brut_prec = st.session_state.get(cle_prix_brut)
  if prix_brut_prec is None or abs(prix_brut_v - float(prix_brut_prec)) > 1e-9:
    st.session_state[cle_prix_brut] = prix_brut_v
    st.session_state[cle_maj_prix] = heure_paris_maintenant()
  dernier_chgt_brut = st.session_state.get(
      cle_maj_prix, heure_paris_maintenant()
  )

  cle_mem = f"{symbole}|{cfg['intervalle']}"
  offset_bucket = round(offset_repere, 2)
  cle_plan = f"{symbole}|{cfg['intervalle']}|xtb:{offset_bucket}"

  aj_auto = obtenir_ajustement_auto(cle_mem)
  bt_info = executer_essais_historiques(cle_mem, df_graph_out, cfg["mult_stop"])

  plan_existant = st.session_state.plans_actifs.get(cle_plan)
  sens_prec = (
      bool(plan_existant["est_hausse"]) if plan_existant is not None else None
  )

  liq = calculer_liquidite_et_structure(
      df_graph_out, prix_g, atr_g, sens_precedent=sens_prec
  )
  if liq_1h is None:
    liq_1h = liq

  hausse_b, bougies_validees, trois_validees = evaluer_3_bougies_persistant(
      df_graph_out,
      liq["sens_brut"],
      liq["retournement_rapide"],
      liq["ema_9"],
      liq["ema_21"],
      liq["rsi_act"],
      filtre_rsi_tendance,
      verrou_3_bougies,
      simuler_3_3,
  )

  # Hiérarchie 1h + 5m : si 1h et 5m sont alignés, le signal principal suit ce sens
  b1h = (hierarchie.get("1h") or {}).get("biais")
  b5m = (hierarchie.get("5m") or {}).get("biais")
  if hierarchie.get("aligne_1h_5m") and b1h is not None:
    hausse_b = bool(b1h)

  biais_j = journee_info["biais_jour"]
  aligne_journee = (
      True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  )

  if mode_journee.startswith("Option A") and biais_j is not None:
    if (
        not aligne_journee
        and not liq["retournement_rapide"]
        and not trois_validees
        and not hierarchie.get("aligne_1h_5m")
    ):
      hausse_b = bool(biais_j)
      aligne_journee = True

  if aligne_journee and biais_j is not None:
    alignement_txt = "ALIGNÉ AVEC LA JOURNÉE (1d)"
  elif biais_j is None:
    alignement_txt = "JOURNÉE EN RANGE / NEUTRE"
  else:
    alignement_txt = "À CONTRE-SENS DE LA JOURNÉE (1d — prudence)"

  figures_info = detecter_figures_reversement(
      df_graph_out, atr_g, prix_g, aj_auto.get("figures_stats")
  )
  choch_info = figures_info.get("choch", {})
  dist_cup = figures_info.get("dist_cup", {})
  contre_signal = detecter_faux_signal_et_contre_signal(
      df_calc_out, atr_g, prix_v, choch_info, dist_cup
  )

  # Option B : si faux signal détecté, on signale explicitement le contre-sens
  if contre_signal.get("faux_signal") and contre_signal.get("contre_sens") is not None:
    hausse_b = bool(contre_signal["contre_sens"])

  bsl = sorted(liq["bsl"])
  ssl = sorted(liq["ssl"], reverse=True)
  mult_stop_effectif = max(
      0.5, cfg["mult_stop"] + float(aj_auto["mult_stop_bonus"])
  )
  dist_s = max(atr_g * mult_stop_effectif, prix_v * 0.0025)
  pas_secours = max(atr_g * (0.65 if mode_scalp_5m else 0.85), prix_v * 0.003)

  tp1_atteint_plan = False
  tp2_atteint_plan = False
  tp3_franchi_plan = False
  stop_touche_plan = False
  recalibre_apres_stop = False
  note_paliers = (
      f"Plan fluide XTB {cfg['intervalle']} (1h+5m / contexte 1d / trigger 1m)"
  )

  haut_rapide = float(df_calc_out["High"].iloc[-3:].max())
  bas_rapide = float(df_calc_out["Low"].iloc[-3:].min())

  entree_calc, etat_entree_txt, tp1_bougie_calc = calculer_entree_et_tp1_bougie(
      hausse_b,
      prix_v,
      atr_g,
      spread_val,
      liq,
      dist_s,
      df_calc_out,
      marge_bonus=float(aj_auto["marge_entree_bonus"]),
      mode_scalp_5m=mode_scalp_5m,
  )

  gain_min_u = max(
      spread_val * 2.2,
      atr_g * (0.65 if mode_scalp_5m else 0.50),
      atr_1h * 0.22,
      prix_v * 0.0018,
  )
  if hausse_b:
    cibles_h = [
        x for x in liq_1h["bsl"] if float(x) > entree_calc + gain_min_u * 0.6
    ]
    tp1_h = min(cibles_h) if cibles_h else entree_calc + atr_1h * 0.55
    poids_court = 0.50 if mode_scalp_5m else 0.70
    tp1_moy = poids_court * tp1_bougie_calc + (1.0 - poids_court) * tp1_h
    tp1_bougie_calc = max(tp1_moy, entree_calc + gain_min_u)
  else:
    cibles_b = [
        x for x in liq_1h["ssl"] if float(x) < entree_calc - gain_min_u * 0.6
    ]
    tp1_h = (
        max(cibles_b) if cibles_b else max(0.0001, entree_calc - atr_1h * 0.55)
    )
    poids_court = 0.50 if mode_scalp_5m else 0.70
    tp1_moy = poids_court * tp1_bougie_calc + (1.0 - poids_court) * tp1_h
    tp1_bougie_calc = max(0.0001, min(tp1_moy, entree_calc - gain_min_u))

  mult_tp1_effectif = float(
      np.clip(1.0 + float(aj_auto.get("mult_tp1_bonus", 0.0)), 0.55, 1.35)
  )
  tp1_bougie_calc = (
      entree_calc + (tp1_bougie_calc - entree_calc) * mult_tp1_effectif
  )

  if plan_existant is not None:
    est_h_prev = bool(plan_existant["est_hausse"])
    if est_h_prev:
      tp1_atteint_plan = (
          prix_v >= plan_existant["tp1"] or haut_rapide >= plan_existant["tp1"]
      )
      tp2_atteint_plan = (
          prix_v >= plan_existant["tp2"] or haut_rapide >= plan_existant["tp2"]
      )
      tp3_franchi_plan = (
          prix_v >= plan_existant["tp3"] or haut_rapide >= plan_existant["tp3"]
      )
      stop_touche_plan = (
          prix_v <= plan_existant["stop"] or bas_rapide <= plan_existant["stop"]
      )
    else:
      tp1_atteint_plan = (
          prix_v <= plan_existant["tp1"] or bas_rapide <= plan_existant["tp1"]
      )
      tp2_atteint_plan = (
          prix_v <= plan_existant["tp2"] or bas_rapide <= plan_existant["tp2"]
      )
      tp3_franchi_plan = (
          prix_v <= plan_existant["tp3"] or bas_rapide <= plan_existant["tp3"]
      )
      stop_touche_plan = (
          prix_v >= plan_existant["stop"] or haut_rapide >= plan_existant["stop"]
      )

    retour_dans_sens_prevu = (
        stop_touche_plan
        and est_h_prev == hausse_b
        and (
            (est_h_prev and prix_v > plan_existant["stop"])
            or ((not est_h_prev) and prix_v < plan_existant["stop"])
        )
    )

    if retour_dans_sens_prevu:
      recalibre_apres_stop = True
      hausse_b = est_h_prev
      entree_v = entree_calc
      if hausse_b:
        base_bas = min(liq["plus_bas_8"], plan_existant["stop"])
        stop_v = max(
            0.0001, base_bas - max(atr_g * 0.55, pas_secours * 0.4)
        )
        tp1_v = max(tp1_bougie_calc, entree_v + pas_secours * 0.55)
        tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
        tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
        lim_v = tp1_v
        direction_txt = "SCÉNARIO BUY RECALIBRÉ (APRÈS STOP) → ACHETER"
      else:
        base_haut = max(liq["plus_haut_8"], plan_existant["stop"])
        stop_v = base_haut + max(atr_g * 0.55, pas_secours * 0.4)
        tp1_v = max(0.0001, min(tp1_bougie_calc, entree_v - pas_secours * 0.55))
        tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
        tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
        lim_v = tp1_v
        direction_txt = "SCÉNARIO SELL RECALIBRÉ (APRÈS STOP) → VENDRE"
      note_paliers = (
          "Stop touché puis retour dans le sens prévu → Stop élargi & TP1-TP3"
          " recalibrés"
      )
    elif not tp3_franchi_plan and est_h_prev == hausse_b:
      entree_v = entree_calc
      tp1_v = tp1_bougie_calc if not tp1_atteint_plan else plan_existant["tp1"]
      lim_v = tp1_v
      if hausse_b:
        stop_v = (
            max(plan_existant["stop"], entree_v - dist_s * 0.85)
            if tp1_atteint_plan
            else plan_existant["stop"]
        )
      else:
        stop_v = (
            min(plan_existant["stop"], entree_v + dist_s * 0.85)
            if tp1_atteint_plan
            else plan_existant["stop"]
        )
      direction_txt = plan_existant["direction"]

      if tp1_atteint_plan:
        facteur_allure = 0.65 if liq["ralentissement"] else 1.15
        if hausse_b:
          tp2_v = max(
              tp1_v + pas_secours * 0.5 * facteur_allure,
              bsl[1]
              if len(bsl) > 1
              else tp1_v + pas_secours * facteur_allure,
          )
          tp3_v = max(
              tp2_v + pas_secours * 0.5 * facteur_allure,
              bsl[2]
              if len(bsl) > 2
              else tp2_v + pas_secours * facteur_allure,
          )
        else:
          tp2_v = max(
              0.0001,
              min(
                  tp1_v - pas_secours * 0.5 * facteur_allure,
                  ssl[1]
                  if len(ssl) > 1
                  else tp1_v - pas_secours * facteur_allure,
              ),
          )
          tp3_v = max(
              0.0001,
              min(
                  tp2_v - pas_secours * 0.5 * facteur_allure,
                  ssl[2]
                  if len(ssl) > 2
                  else tp2_v - pas_secours * facteur_allure,
              ),
          )
        note_paliers = (
            "TP1 validé ✓ → mouvement ralenti : TP2/TP3 rapprochés"
            if liq["ralentissement"]
            else "TP1 validé ✓ → poussée active : TP2/TP3 étendus"
        )
      else:
        if hausse_b:
          tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
          tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
        else:
          tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
          tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
    else:
      entree_v = entree_calc
      if hausse_b:
        tp1_v = tp1_bougie_calc
        tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
        tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
        lim_v = tp1_v
        stop_v = max(0.0001, entree_v - dist_s)
        direction_txt = (
            "CONTRE-SIGNAL BUY (PIÈGE BAISSIER) → ACHETER"
            if contre_signal.get("faux_signal")
            else "SCÉNARIO BUY (HAUSSE) → ACHETER"
        )
      else:
        tp1_v = tp1_bougie_calc
        tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
        tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
        lim_v = tp1_v
        stop_v = entree_v + dist_s
        direction_txt = (
            "CONTRE-SIGNAL SELL (PIÈGE HAUSSIER) → VENDRE"
            if contre_signal.get("faux_signal")
            else "SCÉNARIO SELL (BAISSE) → VENDRE"
        )
  else:
    entree_v = entree_calc
    if hausse_b:
      tp1_v = tp1_bougie_calc
      tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
      tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
      lim_v = tp1_v
      stop_v = max(0.0001, entree_v - dist_s)
      direction_txt = (
          "CONTRE-SIGNAL BUY (PIÈGE BAISSIER) → ACHETER"
          if contre_signal.get("faux_signal")
          else "SCÉNARIO BUY (HAUSSE) → ACHETER"
      )
    else:
      tp1_v = tp1_bougie_calc
      tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
      tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
      lim_v = tp1_v
      stop_v = entree_v + dist_s
      direction_txt = (
          "CONTRE-SIGNAL SELL (PIÈGE HAUSSIER) → VENDRE"
          if contre_signal.get("faux_signal")
          else "SCÉNARIO SELL (BAISSE) → VENDRE"
      )

  stop_v, note_figure_stop = ajuster_stop_selon_figures(
      hausse_b, entree_v, stop_v, dist_s, atr_g, prix_v, figures_info
  )
  if note_figure_stop:
    note_paliers = f"{note_paliers} | {note_figure_stop}"

  etat_niveaux_txt = (
      f"TP1: {'✓' if tp1_atteint_plan else '⏳'} | "
      f"TP2: {'✓' if tp2_atteint_plan else '⏳'} | "
      f"TP3: {'✓' if tp3_franchi_plan else '⏳'} | "
      f"Stop: {'⚠️ touché (recalibré)' if recalibre_apres_stop else ('🛑 touché' if stop_touche_plan else '✓ intact')}"
  )

  st.session_state.plans_actifs[cle_plan] = {
      "est_hausse": hausse_b,
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "direction": direction_txt,
  }

  suivi_virtuel = mettre_a_jour_trade_virtuel(
      cle_plan=cle_plan,
      cle_mem=cle_mem,
      symbole=symbole,
      horizon_txt=cfg["intervalle"],
      est_hausse=hausse_b,
      entree_v=entree_v,
      stop_v=stop_v,
      tp1_v=tp1_v,
      tp2_v=tp2_v,
      tp3_v=tp3_v,
      prix_v=prix_v,
      haut_rapide=haut_rapide,
      bas_rapide=bas_rapide,
      offset_repere=offset_repere,
      figures_actives=(
          figures_info["noms_haussiers"]
          if hausse_b
          else figures_info["noms_baissiers"]
      ),
      df_calc=df_calc_out,
  )

  repli_info = evaluer_et_suivre_repli(
      cle_plan=cle_plan,
      cle_mem=cle_mem,
      symbole=symbole,
      est_hausse=hausse_b,
      prix_v=prix_v,
      haut_rapide=haut_rapide,
      bas_rapide=bas_rapide,
      stop_v=stop_v,
      tp1_v=tp1_v,
      atr_g=atr_g,
      liq=liq,
      df_calc=df_calc_out,
      aj=aj_auto,
  )

  probas = calculer_probabilites_paliers(
      symbole=symbole,
      intervalle=cfg["intervalle"],
      df_graph=df_graph_out,
      mult_stop=cfg["mult_stop"],
      mult_tp1=float(mult_tp1_effectif),
  )

  seuil_conf_requis = 4 + int(
      suivi_virtuel.get("seuil_confirmation_bonus", 0)
  )
  deux_facteurs_ok = (
      (hausse_b and liq["score_hausse"] >= seuil_conf_requis)
      or ((not hausse_b) and liq["score_baisse"] >= seuil_conf_requis)
  ) and (not liq["compression_active"])
  signal_confirme = bool(
      trois_validees
      or hierarchie.get("aligne_1h_5m")
      or bool(contre_signal.get("faux_signal"))
      or (
          liq["retournement_rapide"]
          and int(suivi_virtuel.get("seuil_confirmation_bonus", 0)) <= 1
      )
      or deux_facteurs_ok
  )
  statut_confirmation = (
      "SIGNAL CONFIRMÉ (1h+5m / SMC)"
      if signal_confirme
      else "À SURVEILLER (CONFIRMATION)"
  )

  marge_alerte = max(atr_g * 0.25, prix_v * 0.0015)

  freq_entree = formater_frequence(probas, "p_entree")
  freq_tp1 = formater_frequence(probas, "p_tp1")
  freq_tp2 = formater_frequence(probas, "p_tp2")
  freq_tp3 = formater_frequence(probas, "p_tp3")
  freq_stop = formater_frequence(probas, "p_stop")

  if hausse_b:
    invalidation_touchee = (prix_v <= stop_v) and not recalibre_apres_stop
    invalidation_proche = (not invalidation_touchee) and (
        prix_v <= stop_v + marge_alerte
        or "fragile" in contexte_txt.lower()
        or "défavorable" in contexte_txt.lower()
    )
    scenario_favori = (
        f"[{statut_confirmation} | {alignement_txt}] HAUSSE (BUY) — Entrée"
        f" idéale {formater_prix(entree_v)} (fréquence historique {freq_entree})"
        f" → TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1}) → TP2"
        f" {formater_prix(tp2_v)} (fréquence historique {freq_tp2}) → TP3"
        f" {formater_prix(tp3_v)} (fréquence historique {freq_tp3}) | Fréquence"
        f" historique Stop : {freq_stop}"
    )
    scenarios = [
        (
            "Scénario 1 (Entrée basse & BUY) : viser l'entrée idéale autour"
            f" de {formater_prix(entree_v)} (fréquence historique {freq_entree})"
            f" puis TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1})"
            f" → TP2 {formater_prix(tp2_v)} (fréquence historique {freq_tp2})"
            f" → TP3 {formater_prix(tp3_v)} (fréquence historique {freq_tp3})."
        ),
        (
            "Scénario 2 (CHoCH / Sweep / OB) : surveiller"
            f" {choch_info.get('type_choch', liq['evenement_smc'])}, la zone"
            f" OB/FVG et le VWAP ({formater_prix(liq['vwap'])})."
        ),
        (
            "Scénario 3 (Invalidation BUY) : passage sous"
            f" {formater_prix(stop_v)} (fréquence historique Stop {freq_stop})"
            " → scénario BUY annulé."
        ),
    ]
  else:
    invalidation_touchee = (prix_v >= stop_v) and not recalibre_apres_stop
    invalidation_proche = (not invalidation_touchee) and (
        prix_v >= stop_v - marge_alerte
        or "fragile" in contexte_txt.lower()
        or "défavorable" in contexte_txt.lower()
    )
    scenario_favori = (
        f"[{statut_confirmation} | {alignement_txt}] BAISSE (SELL) — Entrée"
        f" idéale {formater_prix(entree_v)} (fréquence historique {freq_entree})"
        f" → TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1}) → TP2"
        f" {formater_prix(tp2_v)} (fréquence historique {freq_tp2}) → TP3"
        f" {formater_prix(tp3_v)} (fréquence historique {freq_tp3}) | Fréquence"
        f" historique Stop : {freq_stop}"
    )
    scenarios = [
        (
            "Scénario 1 (Entrée haute & SELL) : viser l'entrée idéale autour"
            f" de {formater_prix(entree_v)} (fréquence historique {freq_entree})"
            f" puis TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1})"
            f" → TP2 {formater_prix(tp2_v)} (fréquence historique {freq_tp2})"
            f" → TP3 {formater_prix(tp3_v)} (fréquence historique {freq_tp3})."
        ),
        (
            "Scénario 2 (CHoCH / Sweep / OB) : surveiller"
            f" {choch_info.get('type_choch', liq['evenement_smc'])}, la zone"
            f" Supply/FVG et le VWAP ({formater_prix(liq['vwap'])})."
        ),
        (
            "Scénario 3 (Invalidation SELL) : reprise au-dessus de"
            f" {formater_prix(stop_v)} (fréquence historique Stop {freq_stop})"
            " → scénario SELL annulé."
        ),
    ]

  if recalibre_apres_stop:
    invalidation_txt = (
        "RECALIBRÉ APRÈS STOP — Stop précédent touché mais marché reparti"
        f" dans le bon sens : nouveau Stop {formater_prix(stop_v)} & TP1"
        f" {formater_prix(tp1_v)}."
    )
  elif invalidation_touchee:
    invalidation_txt = (
        "SCÉNARIO ANNULÉ — Stop / Invalidation franchi(e) à"
        f" {formater_prix(stop_v)} : ne plus suivre ce sens."
    )
  elif invalidation_proche:
    invalidation_txt = (
        "PRUDENCE — NE PAS ENTRER TOUT DE SUITE : zone fragile ou proche de"
        f" l'invalidation ({formater_prix(stop_v)})."
    )
  else:
    invalidation_txt = (
        f"SCÉNARIO VALIDE — Stop / Invalidation à {formater_prix(stop_v)}"
        f" (fréquence historique Stop {freq_stop}) pas encore touché(e)."
    )

  date_jour_txt = maintenant_paris().strftime("%d/%m/%Y")
  risque_v = reservoir * (risque_pct / 100.0)
  stops_du_jour = compter_stops_du_jour(
      st.session_state.journal_virtuel, date_jour_txt
  )
  regles_info = evaluer_regles_avant_trade(
      est_hausse=hausse_b,
      prix_v=prix_v,
      entree_v=entree_v,
      stop_v=stop_v,
      atr_g=atr_g,
      df_graph=df_graph_out,
      figures_info=figures_info,
      contre_signal=contre_signal,
      signal_confirme=signal_confirme,
      invalidation_touchee=invalidation_touchee,
      invalidation_proche=invalidation_proche,
      tp1_atteint=tp1_atteint_plan,
      risque_eur=risque_v,
      reservoir=reservoir,
      risque_pct=risque_pct,
      stops_du_jour=stops_du_jour,
  )

  timing_info = evaluer_mouvement_et_timing(
      df_calc=df_calc_out,
      prix_v=prix_v,
      entree_v=entree_v,
      stop_v=stop_v,
      tp1_v=tp1_v,
      atr_g=atr_g,
      est_hausse=hausse_b,
      compression_active=liq["compression_active"],
      signal_confirme=signal_confirme,
      invalidation_touchee=invalidation_touchee,
      invalidation_proche=invalidation_proche,
      tp1_atteint=tp1_atteint_plan,
  )
  if not regles_info["trade_autorise"]:
    timing_info["bon_moment"] = False
    timing_info["verdict_timing"] = (
        "PAS DE TRADE — " + regles_info["raison_blocage"]
    )

  autres_opp = construire_autres_opportunites(
      prix_v=prix_v,
      atr_g=atr_g,
      spread_val=spread_val,
      liq=liq,
      est_hausse_principal=hausse_b,
      repli_info=repli_info,
      contre_signal=contre_signal,
  )

  risque_u = max(abs(entree_v - stop_v), 1e-9)
  risque_effectif = risque_v * float(regles_info["facteur_taille"])
  qte_v = (
      (risque_effectif / risque_u) if regles_info["trade_autorise"] else 0.0
  )
  gain_net_u = max(0.0, abs(lim_v - entree_v) - spread_val)
  gain_v = (
      risque_effectif * (gain_net_u / risque_u)
      if regles_info["trade_autorise"]
      else 0.0
  )

  return {
      "df": df_graph_out,
      "df_calc": df_calc_out,
      "source_chiffres_txt": source_chiffres_txt,
      "journee_info": journee_info,
      "hierarchie": hierarchie,
      "alignement_txt": alignement_txt,
      "prix": prix_v,
      "dernier_chgt_brut": dernier_chgt_brut,
      "offset_repere": offset_repere,
      "spread_val": spread_val,
      "contexte_txt": contexte_txt,
      "heure_bougie": pd.Timestamp(df_calc_out.index[-1]).strftime("%d/%m %H:%M"),
      "entree": entree_v,
      "etat_entree_txt": etat_entree_txt,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "qte": qte_v,
      "risque_eur": risque_v,
      "risque_effectif_eur": risque_effectif,
      "perte_prevue_eur": regles_info["perte_prevue_eur"],
      "trade_autorise": regles_info["trade_autorise"],
      "raison_blocage": regles_info["raison_blocage"],
      "figures_info": figures_info,
      "contre_signal": contre_signal,
      "regles_info": regles_info,
      "stops_du_jour": stops_du_jour,
      "gain_eur": gain_v,
      "est_hausse": hausse_b,
      "direction": direction_txt,
      "signal_confirme": signal_confirme,
      "statut_confirmation": statut_confirmation,
      "invalidation": invalidation_txt,
      "invalidation_touchee": invalidation_touchee,
      "invalidation_proche": invalidation_proche,
      "tp1_atteint": tp1_atteint_plan,
      "tp2_atteint": tp2_atteint_plan,
      "tp3_franchi": tp3_franchi_plan,
      "recalibre_apres_stop": recalibre_apres_stop,
      "etat_niveaux_txt": etat_niveaux_txt,
      "note_paliers": note_paliers,
      "bougies_validees": bougies_validees,
      "trois_validees": trois_validees,
      "scenario_favori": scenario_favori,
      "scenarios": scenarios,
      "liq": liq,
      "visuel_info": visuel_info,
      "suivi_virtuel": suivi_virtuel,
      "repli_info": repli_info,
      "probas": probas,
      "timing_info": timing_info,
      "bt_info": bt_info,
      "autres_opp": autres_opp,
  }


def mettre_a_jour_tous_actifs_en_arriere_plan() -> dict[str, dict]:
  actifs_prioritaires = [actif_cible]
  for sym in tickers:
    if sym not in actifs_prioritaires:
      actifs_prioritaires.append(sym)
  actifs_prioritaires = actifs_prioritaires[:3]

  resultats = {}
  for sym in actifs_prioritaires:
    sp_sym = float(
        st.session_state.get(
            f"spread_{sym}",
            141.5 if categorie_actif(sym) == "crypto" else 0.5,
        )
    )
    calc_sym = calculer_actif_auto(
        sym, sp_sym, contexte_catalyseur, mode_lecture_journee
    )
    if calc_sym is None:
      calc_sym = st.session_state.dernier_calcul_actif.get(sym)
    if calc_sym is not None:
      st.session_state.dernier_calcul_actif[sym] = calc_sym
      resultats[sym] = calc_sym
  return resultats


def afficher_chiffres_live() -> dict:
  tous_calculs = mettre_a_jour_tous_actifs_en_arriere_plan()
  cible_courante = tous_calculs.get(actif_cible)
  if cible_courante is None:
    st.error(f"Impossible de charger les bougies pour {actif_cible}.")
    st.stop()

  dt_actuel = maintenant_paris()
  marche_info = statut_marche_actif(actif_cible, dt_actuel)
  est_ouvert = bool(marche_info["ouvert"])
  p_actif = profil_actif(actif_cible)
  j_info = cible_courante["journee_info"]
  hier = cible_courante.get("hierarchie", {})

  liq_info = cible_courante["liq"]
  est_hausse = bool(cible_courante["est_hausse"])
  direction_aff = cible_courante["direction"]
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp2_auto = cible_courante["tp2"]
  tp3_auto = cible_courante["tp3"]
  lim_auto = cible_courante["limite"]
  stop_auto = cible_courante["stop"]
  sv = cible_courante["suivi_virtuel"]
  ri = cible_courante["repli_info"]
  probas = cible_courante["probas"]
  t_info = cible_courante["timing_info"]
  bt_info = cible_courante["bt_info"]
  cs = cible_courante.get("contre_signal", {})
  rsi_valeur = (
      float(liq_info["rsi_act"]) if pd.notna(liq_info["rsi_act"]) else 50.0
  )
  heure_exacte = heure_paris_maintenant()
  dernier_chgt_brut = cible_courante["dernier_chgt_brut"]
  offset_act = cible_courante["offset_repere"]

  etat_flux_txt = (
      "GRAPHIQUE FIGÉ (ZOOM LIBRE)"
      if st.session_state.zoom_pause_active
      else (
          f"CHIFFRES {vitesse_sec:g}s / 1h+5m"
          if vitesse_sec > 0
          else "PAUSE MANUELLE"
      )
  )

  if rsi_valeur >= 70:
    zone_rsi_texte = f"Surachat ({rsi_valeur:.1f})"
  elif rsi_valeur <= 30:
    zone_rsi_texte = f"Survente ({rsi_valeur:.1f})"
  else:
    zone_rsi_texte = f"Neutre ({rsi_valeur:.1f})"

  repere_badge = (
      f" | 📍 XTB calé ({offset_act:+.4f})"
      if offset_act != 0.0
      else " | 🌐 Yahoo décalé auto"
  )
  spread_badge = (
      f" | Spread: {spread_points:.2f}" if spread_points > 0 else ""
  )
  mode_jour_badge = (
      "Week-end → BTC prioritaire"
      if est_weekend_paris(dt_actuel)
      else "Semaine → Or prioritaire"
  )

  st.markdown(
      f"### 📊 {p_actif['nom']} ({actif_cible}) — {formater_prix(prix_act)} "
      f"<span style='font-size:0.85rem;color:#94a3b8;'>"
      f"(Chiffres: {cible_courante['source_chiffres_txt']} @"
      f" {cible_courante['heure_bougie']}{repere_badge}{spread_badge})</span> "
      f"| 🕒 {heure_exacte} "
      f"<span style='font-size:0.85rem;color:#fbbf24;'>| Dernier chgt:"
      f" {dernier_chgt_brut}</span> "
      f"<span style='font-size:0.8rem;color:#34d399;'>[{etat_flux_txt} •"
      f" {mode_jour_badge}]</span>",
      unsafe_allow_html=True,
  )

  if not est_ouvert and bloquer_si_ferme:
    st.markdown(
        f"""
        <div class="box-closed">
          ⛔ {marche_info['label']}<br/>
          <span style="font-weight:400;">{marche_info['detail']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        f"""
        <div class="box-open">
          🟢 <b>{marche_info['label']}</b> — {marche_info['detail']}
        </div>
        """,
        unsafe_allow_html=True,
    )

  if cs.get("faux_signal"):
    st.markdown(
        f"""
        <div class="box-inv-warn">
          ⚡ <b>{cs['contre_label']}</b> — {cs['type_piege']} → Entrée
          {formater_prix(cs['entree_contre'])} | Stop
          {formater_prix(cs['stop_contre'])} | TP1
          {formater_prix(cs['tp1_contre'])}
        </div>
        """,
        unsafe_allow_html=True,
    )

  classe_timing = "box-timing-go" if t_info["bon_moment"] else "box-timing-wait"
  st.markdown(
      f"""
      <div class="{classe_timing}">
        ⏱️ <b>Moment d'entrée & TP1 :</b> {t_info['verdict_timing']}<br/>
        ⚡ <b>Radar mouvement :</b> {t_info['etat_mvt']} | <b>Allure vers TP1 :</b> {t_info['allure_tp1']} | 🧪 <b>Essais passés ({bt_info['essais']}, hors spread) :</b> TP1 réussi {bt_info['tp1_pct']}% / Stop {bt_info['stop_pct']}%
      </div>
      """,
      unsafe_allow_html=True,
  )

  def _fmt_ut(cle_ut: str) -> str:
    u = hier.get(cle_ut)
    if not u:
      return "—"
    b = u.get("biais")
    s_b = "BUY" if b is True else ("SELL" if b is False else "RANGE")
    ch = u.get("choch", "")
    tag = f" ({ch})" if ch and ch != "Aucun CHoCH" else ""
    return f"{s_b}{tag}"

  figs = cible_courante.get("figures_info", {})
  reg = cible_courante.get("regles_info", {})
  choch = figs.get("choch", {})
  if figs and reg:
    lignes_fig = []
    for f in figs.get("figures", []):
      sens_fig = "haussier ▲" if int(f.get("biais", 0)) > 0 else "baissier ▼"
      if float(f.get("poids", 1.0)) <= 0:
        statut_fig = f"{f['statut']} — écartée (historique défavorable)"
      else:
        statut_fig = str(f["statut"])
      lignes_fig.append(
          f"• <b>{f['nom']}</b> ({sens_fig}, {statut_fig}) — neckline"
          f" {formater_prix(f['niveau'])} | {f['fiabilite_txt']}"
      )
    figures_html = (
        "<br/>".join(lignes_fig)
        if lignes_fig
        else "• Aucune figure de retournement nette sur les dernières bougies."
    )
    lignes_regles = []
    for r in reg.get("regles", []):
      icone = "✅" if r.get("ok") else "❌"
      lignes_regles.append(
          f"{icone} <b>{r['n']}. {r['titre']} :</b> {r['texte']}"
      )
    regles_html = "<br/>".join(lignes_regles)
    st.markdown(
        f"""
        <div class="box-dual">
          🧭 <b>Hiérarchie UT :</b> 1d (contexte) <b>{_fmt_ut('1d')}</b> | 1h <b>{_fmt_ut('1h')}</b> + 5m <b>{_fmt_ut('5m')}</b> ({"ALIGNÉS ✓" if hier.get("aligne_1h_5m") else "MIXTE"}) | 1m (déclencheur) <b>{_fmt_ut('1m')}</b><br/>
          🔎 <b>CHoCH actif :</b> <b>{choch.get('type_choch', 'Aucun')}</b> — {choch.get('detail', '')}<br/>
          📐 <b>Figures (SMC, Distribution, Cup & Handle, Reversement) :</b><br/>
          {figures_html}<br/><br/>
          🛡️ <b>Règles avant trade :</b><br/>
          {regles_html}<br/>
          <span style="font-size:0.84rem;color:#93c5fd;">Risque effectif :
          <b>{cible_courante.get('risque_effectif_eur', 0.0):.2f} €</b> (perte
          prévue max {reg.get('perte_prevue_eur', 0.0):.2f} €) | Taille
          conseillée : <b>{cible_courante['qte']:.4f}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not reg.get("trade_autorise", True):
      st.markdown(
          f"""
          <div class="box-inv-hit">
            🚫 <b>PAS DE TRADE MAINTENANT</b> — {reg.get('raison_blocage', '')}
          </div>
          """,
          unsafe_allow_html=True,
      )

  resume_double = []
  for sym_double, lib_double in [
      ("GC=F", "Or (GC=F)"),
      ("BTC-USD", "BTC (BTC-USD)"),
  ]:
    calc_d = tous_calculs.get(sym_double)
    if calc_d is not None:
      sv_d = calc_d["suivi_virtuel"]
      pr_d = calc_d["probas"]
      bt_d = calc_d["bt_info"]
      ri_d = calc_d["repli_info"]
      mode_d = (
          f"XTB {calc_d['offset_repere']:+.2f}"
          if calc_d["offset_repere"] != 0.0
          else "Yahoo décalé"
      )
      resume_double.append(
          f"<b>{lib_double}</b> [{mode_d}] : {sv_d['statut']} (Bilan"
          f" {sv_d['wins']}W/{sv_d['losses']}L | Repli"
          f" {ri_d['repli_ok']}✓/{ri_d['repli_ko']}✕ | Essais"
          f" {bt_d['tp1_pct']}% TP1 | TP1 {formater_frequence(pr_d, 'p_tp1')}"
          f" | Stop {formater_frequence(pr_d, 'p_stop')})"
      )
  resume_double_html = "<br/>".join(resume_double)

  st.markdown(
      f"""
      <div class="box-dual">
        🗓️ <b>Journée (1d) :</b> {j_info['sens_txt']} — {j_info['structure']} | <b>{cible_courante['alignement_txt']}</b><br/>
        📉 <b>Repli / descente :</b> Cible <b>{formater_prix(ri['cible_repli'])}</b> | Stop <b>{formater_prix(ri['stop_repli'])}</b> | TP1 <b>{formater_prix(ri['tp1_repli'])}</b> → <b>{ri['statut_repli']}</b><br/>
        🤖 <b>Suivi actifs :</b><br/>{resume_double_html}
      </div>
      """,
      unsafe_allow_html=True,
  )

  if cible_courante["invalidation_touchee"]:
    st.markdown(
        f'<div class="box-inv-hit">🛑 {cible_courante["invalidation"]}</div>',
        unsafe_allow_html=True,
    )
  elif (
      cible_courante["recalibre_apres_stop"]
      or cible_courante["invalidation_proche"]
  ):
    st.markdown(
        f'<div class="box-inv-warn">🔄 {cible_courante["invalidation"]}</div>',
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        f'<div class="box-inv-ok">🟢 {cible_courante["invalidation"]}</div>',
        unsafe_allow_html=True,
    )

  st.markdown(
      f"""
      <div class="box-favori">
        ⭐ <b>Scénario favorisé :</b> {cible_courante['scenario_favori']}<br/>
        <span style="font-size:0.85rem;color:#93c5fd;">Suivi niveaux : <b>{cible_courante['etat_niveaux_txt']}</b> | {p_actif['focus']}</span>
      </div>
      """,
      unsafe_allow_html=True,
  )

  opp_html = "<br/>".join(f"• {o}" for o in cible_courante["autres_opp"])
  st.markdown(
      f"""
      <div class="box-opp">
        💡 <b>Autres opportunités & contre-signaux :</b><br/>{opp_html}
      </div>
      """,
      unsafe_allow_html=True,
  )

  tag_html = (
      f'<span class="tag-up">▲ {direction_aff}</span>'
      if est_hausse
      else f'<span class="tag-down">▼ {direction_aff}</span>'
  )
  conf_badge = (
      '<span class="tag-ok">✓ SIGNAL CONFIRMÉ</span>'
      if cible_courante["signal_confirme"]
      else '<span class="tag-wait">⏳ À SURVEILLER</span>'
  )

  st.markdown(
      f"""
      <div class="box-signal">
        {tag_html} {conf_badge}
        <b>{liq_info['structure_txt']}</b>
        <div class="chips">
          <div class="chip">🎯 <b>Entrée ({formater_frequence(probas, 'p_entree')}) :</b> {formater_prix(entree_auto)}</div>
          <div class="chip">🛑 <b>Stop ({formater_frequence(probas, 'p_stop')}) :</b> {formater_prix(stop_auto)}</div>
          <div class="chip">🎯 <b>TP1 ({formater_frequence(probas, 'p_tp1')}) :</b> {formater_prix(tp1_auto)}</div>
          <div class="chip">🔁 <b>TP2 ({formater_frequence(probas, 'p_tp2')}) :</b> {formater_prix(tp2_auto)}</div>
          <div class="chip">⚡ <b>TP3 ({formater_frequence(probas, 'p_tp3')}) :</b> {formater_prix(tp3_auto)}</div>
          <div class="chip">⚖️ <b>VWAP :</b> {formater_prix(liq_info['vwap'])}</div>
          <div class="chip">📈 <b>RSI (14) :</b> {zone_rsi_texte}</div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  bsl_html = " | ".join(
      formater_statut_bsl(x, prix_act, liq_info["haut_recent"])
      for x in liq_info["bsl"]
  )
  ssl_html = " | ".join(
      formater_statut_ssl(x, prix_act, liq_info["bas_recent"])
      for x in liq_info["ssl"]
  )
  scenarios_html = "<br/>".join(f"• {s}" for s in cible_courante["scenarios"])

  st.markdown(
      f"""
      <div class="box-liq">
        💧 <b>Liquidité $$$ / CRT</b><br/>
        🔴 <b>BSL :</b> {bsl_html} | <b>CRT-D-H :</b> {formater_prix(liq_info['fib_info']['crt_d_h'])}<br/>
        🟢 <b>SSL :</b> {ssl_html} | <b>CRT-D-L :</b> {formater_prix(liq_info['fib_info']['crt_d_l'])}<br/><br/>
        🧭 <b>Scénarios :</b><br/>{scenarios_html}
      </div>
      """,
      unsafe_allow_html=True,
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Prix direct", formater_prix(prix_act), delta=f"Entrée : {formater_prix(entree_auto)}", delta_color="off")
  m2.metric("TP1", formater_prix(lim_auto), delta=f"+{cible_courante['gain_eur']:.2f} € net visés")
  m3.metric("Stop", formater_prix(stop_auto), delta=f"-{cible_courante.get('risque_effectif_eur', cible_courante['risque_eur']):.2f} € max", delta_color="inverse")
  m4.metric("Taille auto", f"{cible_courante['qte']:.4f}", delta=f"Fonds : {reservoir:.2f} €", delta_color="off")

  return cible_courante


def afficher_graphique_seul(cible_courante: dict) -> None:
  df_cible = cible_courante["df"]
  liq_info = cible_courante["liq"]
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp2_auto = cible_courante["tp2"]
  tp3_auto = cible_courante["tp3"]
  lim_auto = cible_courante["limite"]
  stop_auto = cible_courante["stop"]
  ri = cible_courante.get("repli_info", {})
  bt_info = cible_courante.get("bt_info", {})

  fig = make_subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.08,
      row_heights=[0.74, 0.26],
      subplot_titles=(
          f"Bougies {actif_cible} ({cfg['intervalle']}) — SMC / Contre-signal",
          f"RSI (14 — {cfg['intervalle']})",
      ),
  )

  fig.add_trace(
      go.Candlestick(
          x=df_cible.index,
          open=df_cible["Open"],
          high=df_cible["High"],
          low=df_cible["Low"],
          close=df_cible["Close"],
          name="Bougies",
          increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"),
          decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
      ),
      row=1,
      col=1,
  )

  if afficher_essais_graph and bt_info.get("marqueurs"):
    mx_ok = [m["x"] for m in bt_info["marqueurs"] if "✓" in m["issue"]]
    my_ok = [m["y"] for m in bt_info["marqueurs"] if "✓" in m["issue"]]
    mx_ko = [m["x"] for m in bt_info["marqueurs"] if "✓" not in m["issue"]]
    my_ko = [m["y"] for m in bt_info["marqueurs"] if "✓" not in m["issue"]]
    if mx_ok:
      fig.add_trace(
          go.Scatter(x=mx_ok, y=my_ok, mode="markers", name="Backtest TP1 ✓", marker=dict(symbol="triangle-up", size=9, color="#10b981")),
          row=1,
          col=1,
      )
    if mx_ko:
      fig.add_trace(
          go.Scatter(x=mx_ko, y=my_ko, mode="markers", name="Backtest Stop 🛑", marker=dict(symbol="x", size=8, color="#ef4444")),
          row=1,
          col=1,
      )

  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["EMA_21"], name="EMA 21", line=dict(width=1.4, color="#38bdf8")), row=1, col=1)
  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["EMA_50"], name="EMA 50", line=dict(width=1.4, color="#f59e0b")), row=1, col=1)
  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["VWAP"], name="VWAP", line=dict(width=1.6, color="#22d3ee", dash="longdash")), row=1, col=1)

  pas_temps = df_cible.index[-1] - df_cible.index[-2] if len(df_cible) >= 2 else pd.Timedelta(hours=1)
  if afficher_zones_smc:
    if liq_info["obs"]["demand"]:
      d_z = liq_info["obs"]["demand"]
      fig.add_hrect(y0=d_z["bas"], y1=d_z["haut"], fillcolor="rgba(56, 189, 248, 0.14)", line_width=0, row=1, col=1)
    if liq_info["obs"]["supply"]:
      s_z = liq_info["obs"]["supply"]
      fig.add_hrect(y0=s_z["bas"], y1=s_z["haut"], fillcolor="rgba(244, 63, 94, 0.14)", line_width=0, row=1, col=1)

  point_retest = float(ri.get("point_retest_graph", prix_act))
  x_proj = [df_cible.index[-1], df_cible.index[-1] + pas_temps * 2, df_cible.index[-1] + pas_temps * 5, df_cible.index[-1] + pas_temps * 8, df_cible.index[-1] + pas_temps * 11]
  y_proj = [prix_act, point_retest, float(tp1_auto), float(tp2_auto), float(tp3_auto)]
  couleur_sens = "#38bdf8" if est_hausse else "#f87171"

  fig.add_trace(go.Scatter(x=x_proj, y=y_proj, mode="lines+markers", name="Projection TP1→TP3", line=dict(color=couleur_sens, width=2.5), marker=dict(size=7, color=couleur_sens)), row=1, col=1)
  fig.add_hline(y=entree_auto, line_dash="solid", line_width=1.4, line_color="#60a5fa", annotation_text=f"Entrée ({formater_prix(entree_auto)})", row=1, col=1)
  fig.add_hline(y=lim_auto, line_dash="dash", line_width=1.6, line_color="#34d399", annotation_text=f"TP1 ({formater_prix(lim_auto)})", row=1, col=1)
  fig.add_hline(y=stop_auto, line_dash="dash", line_width=1.6, line_color="#f87171", annotation_text=f"Stop ({formater_prix(stop_auto)})", row=1, col=1)

  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["RSI_14"], name="RSI (14)", line=dict(color="#c084fc", width=1.8)), row=2, col=1)
  fig.add_hline(y=70, line_dash="dot", line_color="#f87171", row=2, col=1)
  fig.add_hline(y=50, line_dash="dash", line_color="#94a3b8", row=2, col=1)
  fig.add_hline(y=30, line_dash="dot", line_color="#34d399", row=2, col=1)

  cle_vue = f"{actif_cible}_{horizon_choix}"
  fig.update_layout(
      template="plotly_dark",
      paper_bgcolor="#0b0f17",
      plot_bgcolor="#111827",
      height=620,
      xaxis_rangeslider_visible=False,
      hovermode="x unified",
      uirevision=f"lock_{cle_vue}",
      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
  )
  st.plotly_chart(fig, use_container_width=True, key=f"chart_{cle_vue}", config={"scrollZoom": True, "displayModeBar": True})


def afficher_journal_virtuel() -> None:
  with st.expander("🤖 Journal virtuel, essais backtest & mémoire disque", expanded=False):
    if st.session_state.journal_virtuel:
      st.dataframe(pd.DataFrame(st.session_state.journal_virtuel), use_container_width=True, hide_index=True)
    else:
      st.caption(f"Mémoire locale : {FICHIER_MEMOIRE.name}")


def afficher_lexique_sigles() -> None:
  with st.expander("📖 Lexique / Charte SMC & Figures", expanded=False):
    st.markdown(
        """
        <table class="table-lexique">
          <thead><tr><th>Sigle / Figure</th><th>Rôle dans le script</th></tr></thead>
          <tbody>
            <tr><td><b>1h + 5m / 1d / 1m</b></td><td>1h+5m = signal principal ; 1d = contexte ; 1m = déclencheur.</td></tr>
            <tr><td><b>CHoCH (6 types)</b></td><td>Minor = alerte seule ; Major / Sweep + CHoCH / Flip = retournement ou contre-signal.</td></tr>
            <tr><td><b>Faux signal (Option B)</b></td><td>Balayage/réintégration → affiche un contre-signal explicite (BUY ou SELL).</td></tr>
            <tr><td><b>Distribution & Cup & Handle</b></td><td>Cup & Handle = continuation BUY filtrée ; bloquée/inversée sous Distribution ou si réintégration.</td></tr>
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


auto_chiffres_actif = (vitesse_sec > 0) and (not st.session_state.zoom_pause_active)
if hasattr(st, "fragment") and auto_chiffres_actif:
  @st.fragment(run_every=float(vitesse_sec))
  def _fragment_chiffres() -> None:
    afficher_chiffres_live()
  _fragment_chiffres()
else:
  afficher_chiffres_live()

donnees_graph = st.session_state.dernier_calcul_actif.get(actif_cible)
if donnees_graph is None:
  donnees_graph = calculer_actif_auto(actif_cible, float(spread_points), contexte_catalyseur, mode_lecture_journee)
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_journal_virtuel()
afficher_lexique_sigles()
