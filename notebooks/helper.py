from evaluation.evaluator import plot_fundamental_diagram

def plot_fd_comparison(
    axs, density, velocity, scatter=True, label="", color="orange", markercolor="orange", bin_width=0.4, linestyle='solid', alpha=0.2, size=5,
    legend=True, rasterized=False, start_frame=0, end_frame=-1, marker='.', set_xlabel=True, set_ylabel=True
):
    window = slice(start_frame, end_frame)
    flow = density * velocity

    if scatter:
        axs[0].scatter(density[window], velocity[window], color=markercolor, s=size, alpha=alpha, edgecolors='none', rasterized=rasterized,
                      marker=marker)
    axs[0] = plot_fundamental_diagram(axs[0], density[window], velocity[window], color=color, label=label, bin_width=bin_width,
                                                linestyle=linestyle)
    if scatter:
        axs[1].scatter(density[window], flow[window], color=markercolor, s=size, alpha=alpha, edgecolors='none', rasterized=rasterized,
                      marker=marker)
    axs[1] = plot_fundamental_diagram(axs[1], density[window], flow[window], color=color, label=label, bin_width=bin_width,
                                               linestyle=linestyle)
    
    if legend:
        axs[0].legend(frameon=False, fontsize=8)
        axs[1].legend(frameon=False, fontsize=8)

    if set_ylabel:
        axs[0].set_ylabel(r'$v$ [$m/s$]')
        axs[1].set_ylabel(r'$J_s$ [$P/m/s$]')
    if set_xlabel:
        axs[0].set_xlabel(r'$\rho$ [$P/m^2$]')
        axs[1].set_xlabel(r'$\rho$ [$P/m^2$]')

def calculate_fd_metrics(density, flow, speed, name="Model"):
    mids, flow_binned = get_binned_data(density, flow)
    _, velocity_binned = get_binned_data(density, speed)

    capacity = np.nanmax(flow_binned)
    max_velocity = np.nanmax(velocity_binned)
    critical_density = mids[np.nanargmax(flow_binned)]
    
    return {
        "Model": name,
        "Capacity (P/m/s)": capacity,
        "Critical Density (P/m²)": critical_density,
        "Free-flow Velocity (m/s)": max_velocity,
        "Max Density": np.nanmax(density),
        "Max Flow": np.nanmax(flow),
        "Max Velocity": np.nanmax(speed),
        "Avg Density": np.nanmean(density),
        "Avg Flow": np.nanmean(flow),
        "Avg Velocity": np.nanmean(speed)
    }