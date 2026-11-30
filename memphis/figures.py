import plotly.express as px


def top_crimes(top_crimes, values):
    fig = px.bar(top_crimes, x='Count', y='Crime Type', orientation='h', title='Top 10 Most Frequent Offenses in Memphis', color='Count', color_continuous_scale='Reds')
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    return fig


def monthly_crimes(monthly_crimes, values):
    fig2 = px.line(monthly_crimes, x='Month', y='Incident Count', title='Monthly Public Safety Incidents (Jan 2020 - Apr 2026)', markers=True)
    return fig2


def severity_map(viz_sample, values):
    fig = px.scatter_map(
        viz_sample,
        lat="latitude",
        lon="longitude",
        color="severity",
        color_discrete_map={'Part One (Severe)': 'red', 'Part Two (Minor)': 'blue'},
        title='Interactive Geographic Overlap: Part One vs. Part Two Crimes',
        opacity=0.3,
        zoom=10,
        center={'lat': 35.125, 'lon': -89.94},
        height=600,
    )

    fig.update_layout(
        map_style='carto-positron',
        legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='left', x=0),
        margin={'r': 10, 't': 75, 'l': 10, 'b': 10}
    )

    return fig


def severity_by_hour(viz_sample, values):
    fig_hour = px.histogram(
        viz_sample,
        x="hour",
        color="severity",
        barmode="group",
        title="Crime Volume by Hour of Day: Part One vs. Part Two",
        color_discrete_map={'Part One (Severe)': 'red', 'Part Two (Minor)': 'blue'},
        labels={"hour": "Hour of Day (0-23)"},
        nbins=24
    )

    fig_hour.update_layout(bargap=0.1)
    return fig_hour


def severity_by_day(viz_sample, values):
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    fig_day = px.histogram(
        viz_sample,
        x="day_of_week",
        color="severity",
        barmode="group",
        title="Crime Volume by Day of Week: Part One vs. Part Two",
        color_discrete_map={'Part One (Severe)': 'red', 'Part Two (Minor)': 'blue'},
        category_orders={"day_of_week": day_order}
    )

    fig_day.update_layout(bargap=0.1)
    return fig_day


def elbow(metrics_df, values):
    fig_elbow = px.line(
        metrics_df,
        x='K',
        y='KMeans_Inertia_M',
        markers=True,
        title='K-Means Elbow Curve',
        labels={'K': 'Number of Clusters (K)', 'KMeans_Inertia_M': 'Inertia (Millions of km²)'}
    )
    fig_elbow.update_xaxes(dtick=1)
    return fig_elbow


def baseline_silhouette(metrics_df, values):
    sil_long = metrics_df.melt(
        id_vars='K',
        value_vars=['KMeans_Silhouette', 'Hierarchical_Silhouette'],
        var_name='Model',
        value_name='Silhouette Score'
    )
    sil_long['Model'] = sil_long['Model'].replace({
        'KMeans_Silhouette': 'K-Means (612k)',
        'Hierarchical_Silhouette': 'Hierarchical Ward (8k)'
    })

    fig_sil = px.line(
        sil_long,
        x='K',
        y='Silhouette Score',
        color='Model',
        markers=True,
        title='Baseline Silhouette Score Comparison: K-Means vs. Hierarchical Ward'
    )
    fig_sil.update_xaxes(dtick=1)
    return fig_sil


def kmeans_map(hier_sample, values):
    fig_km = px.scatter_map(
        hier_sample,
        lat='latitude',
        lon='longitude',
        color='kmeans_cluster',
        title=f"Baseline K-Means Geographic Partitions (K = {values['best_k']})",
        zoom=10,
        center={'lat': 35.125, 'lon': -89.94},
        height=600,
        opacity=0.6
    )

    fig_km.update_layout(
        map_style='carto-positron',
        legend_title_text='K-Means Zone',
        legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='left', x=0),
        margin={'r': 10, 't': 75, 'l': 10, 'b': 10}
    )

    return fig_km


def hier_map(hier_sample, values):
    fig_hc = px.scatter_map(
        hier_sample,
        lat='latitude',
        lon='longitude',
        color='hier_cluster',
        title=f"Baseline Hierarchical Ward Geographic Partitions (K = {values['best_k']})",
        zoom=10,
        center={'lat': 35.125, 'lon': -89.94},
        height=600,
        opacity=0.6
    )

    fig_hc.update_layout(
        map_style='carto-positron',
        legend_title_text='Ward Zone',
        legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='left', x=0),
        margin={'r': 10, 't': 75, 'l': 10, 'b': 10}
    )

    return fig_hc


def kdist(kdist_df, values):
    k = values['k']
    fig_kdist = px.line(
        kdist_df,
        x='Sorted_Index',
        y='Distance_m',
        color='Slice',
        title=f'Haversine k-Distance Graph (k = {k}) Across All 4 Slices',
        labels={'Sorted_Index': 'Points Sorted by Distance (0 to 25,000)', 'Distance_m': f'Distance to {k}th Nearest Crime (Meters)'}
    )
    fig_kdist.update_yaxes(range=[0, 2000])
    return fig_kdist


def sweep_hotspots(sweep_df, values):
    fig_sweep = px.line(
        sweep_df,
        x='eps_m',
        y='Hotspots',
        color='Slice',
        markers=True,
        hover_data=['In_Hotspots_%', 'Largest_Cluster_Share_%'],
        title='DBSCAN Sensitivity Sweep: Distinct Hotspots Discovered by Radius (eps)',
        labels={'eps_m': 'Search Radius eps (Meters)', 'Hotspots': 'Number of Distinct Hotspots'}
    )
    fig_sweep.update_xaxes(dtick=50)
    return fig_sweep


def sweep_in_hotspots(sweep_df, values):
    fig_sweep = px.line(
        sweep_df,
        x='eps_m',
        y='In_Hotspots_%',
        color='Slice',
        markers=True,
        hover_data=['Hotspots', 'Largest_Cluster_Share_%'],
        title='DBSCAN Sensitivity Sweep: Percent of Points in Hotspots Discovered by Radius (eps)',
        labels={'eps_m': 'Search Radius eps (Meters)', 'In_Hotspots_%': 'Percent of Points in Hotspots'}
    )
    fig_sweep.update_xaxes(dtick=50)
    return fig_sweep


def sweep_largest_share(sweep_df, values):
    fig_sweep = px.line(
        sweep_df,
        x='eps_m',
        y='Largest_Cluster_Share_%',
        color='Slice',
        markers=True,
        hover_data=['Hotspots', 'In_Hotspots_%'],
        title='DBSCAN Sensitivity Sweep: Largest Hotspot Share (%) by Radius (eps)',
        labels={'eps_m': 'Search Radius eps (Meters)', 'Largest_Cluster_Share_%': 'Percent of Clustered Points in Largest Hotspot'}
    )
    fig_sweep.update_xaxes(dtick=50)
    return fig_sweep


def density_benchmark(comp_df, values):
    fig_bench = px.bar(
        comp_df,
        x='Slice',
        y='NonNoise_Silhouette',
        color='Algorithm',
        barmode='group',
        text='NonNoise_Silhouette',
        title='Density Clustering Benchmark: DBSCAN (300m) vs. HDBSCAN (Non-Noise Silhouette)',
        labels={'NonNoise_Silhouette': 'Silhouette Score'}
    )
    fig_bench.update_traces(texttemplate='%{y:.4f}', textposition='outside')
    fig_bench.add_hline(
        y=0.4308,
        line_dash='dash',
        line_color='gray',
        annotation_text='Best Baseline K-Means (0.4308)',
        annotation_position='top right'
    )
    fig_bench.update_yaxes(range=[0, 0.78])
    return fig_bench


def hotspot_grid(grid_df, values):
    palette = px.colors.qualitative.Dark24
    color_map = {'Noise': '#d8d8d8', **{f'H{i}': palette[i] for i in range(12)}}

    fig_grid = px.scatter(
        grid_df,
        x='longitude',
        y='latitude',
        color='Color_Group',
        color_discrete_map=color_map,
        facet_row='Crime_Type',
        facet_col='Time_of_Day',
        category_orders={
            'Color_Group': ['Noise'] + [f'H{i}' for i in range(12)],
            'Crime_Type': ['Property', 'Personal'],
            'Time_of_Day': ['Daytime', 'Nighttime']
        },
        hover_name='street_name',
        hover_data={'zip_code': True, 'ucr_description': True, 'dbscan_cluster': True, 'Color_Group': False},
        render_mode='webgl',
        height=820,
        width=960,
        title='Memphis Crime Hotspots (300m Haversine DBSCAN): Crime Type x Time of Day'
    )

    fig_grid.update_traces(marker=dict(size=3, opacity=0.75))
    fig_grid.update_traces(selector=dict(name='Noise'), marker=dict(size=2, opacity=0.3))
    fig_grid.update_layout(showlegend=False)
    return fig_grid


def _comparison_map(plot_df, label_a, label_b, label_shared, colors, title):
    fig = px.scatter_map(
        plot_df,
        lat='latitude',
        lon='longitude',
        color='Zone_Type',
        color_discrete_map=colors,
        category_orders={'Zone_Type': [label_shared, label_a, label_b]},
        hover_name='street_name',
        hover_data={
            'zip_code': True,
            'precinct': True,
            'ucr_description': True,
            'latitude': ':.3f',
            'longitude': ':.3f',
            'Zone_Type': False
        },
        zoom=10.2,
        center={'lat': 35.125, 'lon': -89.94},
        height=620,
        opacity=0.65,
        title=title
    )
    fig.update_layout(
        map_style='carto-positron',
        legend_title_text='',
        legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='left', x=0),
        margin={'r': 10, 't': 75, 'l': 10, 'b': 10}
    )
    return fig


def comparison_map_1(plot_df, values):
    return _comparison_map(
        plot_df,
        label_a='Property-Only Hotspot',
        label_b='Personal-Only Hotspot',
        label_shared='Shared Core (Both Crime Types)',
        colors={
            'Property-Only Hotspot': '#1f77b4',
            'Personal-Only Hotspot': '#d62728',
            'Shared Core (Both Crime Types)': '#9467bd'
        },
        title='Map 1: Geographic Separation — Daytime Property vs. Personal Hotspots (300m DBSCAN)'
    )


def comparison_map_2(plot_df, values):
    return _comparison_map(
        plot_df,
        label_a='Property-Only Hotspot',
        label_b='Personal-Only Hotspot',
        label_shared='Shared Core (Both Crime Types)',
        colors={
            'Property-Only Hotspot': '#1f77b4',
            'Personal-Only Hotspot': '#d62728',
            'Shared Core (Both Crime Types)': '#9467bd'
        },
        title='Map 2: Geographic Separation — Nighttime Property vs. Personal Hotspots (300m DBSCAN)'
    )


def comparison_map_3(plot_df, values):
    return _comparison_map(
        plot_df,
        label_a='Daytime-Only',
        label_b='Nighttime-Only',
        label_shared='Persistent Core (Day & Night)',
        colors={
            'Daytime-Only': '#ff7f0e',
            'Nighttime-Only': '#17becf',
            'Persistent Core (Day & Night)': '#7f7f7f'
        },
        title='Map 3: Property Crime Hotspot Boundary Shifts (Daytime vs. Nighttime)'
    )


def comparison_map_4(plot_df, values):
    return _comparison_map(
        plot_df,
        label_a='Daytime-Only (Vanishing After 6 PM)',
        label_b='Nighttime-Only (Emerging After 6 PM)',
        label_shared='Persistent Core (Day & Night)',
        colors={
            'Daytime-Only (Vanishing After 6 PM)': '#ff7f0e',
            'Nighttime-Only (Emerging After 6 PM)': '#9467bd',
            'Persistent Core (Day & Night)': '#7f7f7f'
        },
        title='Map 4: Personal Crime Hotspot Boundary Shifts (Daytime vs. Nighttime)'
    )


FIGURES = {
    'top_crimes': top_crimes,
    'monthly_crimes': monthly_crimes,
    'severity_map': severity_map,
    'severity_by_hour': severity_by_hour,
    'severity_by_day': severity_by_day,
    'elbow': elbow,
    'baseline_silhouette': baseline_silhouette,
    'kmeans_map': kmeans_map,
    'hier_map': hier_map,
    'kdist': kdist,
    'sweep_hotspots': sweep_hotspots,
    'sweep_in_hotspots': sweep_in_hotspots,
    'sweep_largest_share': sweep_largest_share,
    'density_benchmark': density_benchmark,
    'hotspot_grid': hotspot_grid,
    'comparison_map_1': comparison_map_1,
    'comparison_map_2': comparison_map_2,
    'comparison_map_3': comparison_map_3,
    'comparison_map_4': comparison_map_4,
}
