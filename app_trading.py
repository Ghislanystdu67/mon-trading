def afficher_graphique_vp_supplementaire(cible: dict) -> None:
    if not afficher_graph_vp:
        return
    df_30, vp, frvp = cible.get("df_m30"), cible.get("vp_veille", {}), cible.get("frvp_struct", {})
    if df_30 is None or df_30.empty or not vp.get("valide"):
        return
    sens_prob = "HAUSSE probable" if cible.get("est_hausse") else "BAISSE probable"
    st.markdown(
        f"### 📦 Graphique 2 — M30 Sessions & Volume Profile réf. ({vp['date_veille']}) • "
        f"**{sens_prob}** • *{cible.get('badge_fig_m30', 'Neutre')}*"
    )
    st.markdown(construire_carte_niveaux(cible, f'{actif_cible} (M30 • réf. {vp["date_veille"]})', avec_journee=True), unsafe_allow_html=True)

    df_v = df_30.tail(min(len(df_30), 80))
    low_min = float(df_v["Low"].min())
    high_max = float(df_v["High"].max())
    amp_v = max(high_max - low_min, max(high_max * 0.01, 1e-6))
    y_min = low_min - amp_v * 0.12
    y_max = high_max + amp_v * 0.12

    def _dans_fenetre(val: float | None) -> bool:
        if not _est_nombre_fini(val):
            return False
        v = float(val)
        return (low_min - amp_v * 0.65) <= v <= (high_max + amp_v * 0.65)

    fig_vp = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.83, 0.17], horizontal_spacing=0.012)
    fig_vp.add_trace(
        go.Candlestick(
            x=df_v.index, open=df_v["Open"], high=df_v["High"], low=df_v["Low"], close=df_v["Close"],
            name="M30",
            increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"),
            decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
        ),
        row=1, col=1,
    )

    jours_v = pd.Series(df_v.index.date)
    for i_d in range(1, len(df_v)):
        if jours_v.iloc[i_d] != jours_v.iloc[i_d - 1]:
            fig_vp.add_vline(x=df_v.index[i_d], line_dash="dot", line_width=1.2, line_color="#64748b", row=1, col=1)

    for yv, col, lbl in [(vp["vah"], "#38bdf8", "VAH réf."), (vp["poc"], "#facc15", "POC réf."), (vp["val"], "#a78bfa", "VAL réf.")]:
        if _dans_fenetre(yv):
            ajouter_niveau_droit(fig_vp, yv, lbl, col, row=1, col=1, x_paper=1.004, width=1.6)

    if _dans_fenetre(frvp.get("poc_structure")):
        ajouter_niveau_droit(fig_vp, frvp["poc_structure"], "POC FRVP", "#fde047", row=1, col=1, x_paper=1.004, dash="dashdot", width=1.4)

    moy = vp.get("moy_veille") or {}
    if _dans_fenetre(moy.get("mid_j1")):
        ajouter_niveau_droit(fig_vp, moy["mid_j1"], "MOY réf.", "#f59e0b", row=1, col=1, x_paper=1.004, dash="dashdot", width=1.2)

    for yv, col, lbl in [
        (cible["entree"], "#60a5fa", "ENTRÉE"),
        (cible["stop"], "#f87171", "SL"),
        (cible["tp1"], "#6ee7b7", "TP1"),
        (cible["sortie"], "#10b981", "SORTIE"),
    ]:
        if _dans_fenetre(yv):
            ajouter_niveau_droit(fig_vp, yv, lbl, col, row=1, col=1, x_paper=1.004, dash="dot", width=1.2)

    if afficher_essais_graph and cible.get("audit_g2", {}).get("marqueurs"):
        for issue, sym, col in [("GAGNÉ", "triangle-up", "#10b981"), ("PERDU", "triangle-down", "#ef4444"), ("PERDU_SL_COURT", "x", "#f97316"), ("PERDU_ENTREE", "diamond", "#ef4444")]:
            pts = [m for m in cible["audit_g2"]["marqueurs"] if m["issue"] == issue and m["x"] >= df_v.index[0]]
            if pts:
                fig_vp.add_trace(go.Scatter(x=[m["x"] for m in pts], y=[m["y"] for m in pts], mode="markers", name=f"M30 {issue}", marker=dict(symbol=sym, size=8, color=col)), row=1, col=1)

    mask_vp = (vp["bins_prix"] >= y_min) & (vp["bins_prix"] <= y_max)
    fig_vp.add_trace(
        go.Bar(
            x=np.asarray(vp["bins_vol"])[mask_vp],
            y=np.asarray(vp["bins_prix"])[mask_vp],
            orientation="h",
            name="Profil réf.",
            marker=dict(color="rgba(56, 189, 248, 0.45)"),
        ),
        row=1, col=2,
    )

    fig_vp.update_layout(
        template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827",
        autosize=True, height=620, xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0.0, font=dict(size=8.5), bgcolor="rgba(15, 23, 42, 0.75)", tracegroupgap=6),
        margin=dict(l=2, r=86, t=34, b=88),
    )
    fig_vp.update_yaxes(range=[y_min, y_max], tickfont=dict(size=8.5), row=1, col=1)
    fig_vp.update_xaxes(tickfont=dict(size=8.5), row=1, col=1)
    fig_vp.update_xaxes(showticklabels=False, row=1, col=2)
    afficher_plotly_plein_ecran(fig_vp, key=f"chart_vp_{actif_cible}", config={"scrollZoom": True, "displayModeBar": True})
    afficher_legende_pie(avec_vp=True)