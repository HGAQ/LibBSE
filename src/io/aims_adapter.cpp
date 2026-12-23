#include "aims_adapter.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{

bool basis_identifies_aims(const fs::path &input_dir)
{
    std::ifstream input(input_dir / "basis_out");
    int atoms = 0;
    int nao = 0;
    int naux = 0;
    std::string producer;
    return input && (input >> atoms >> nao >> naux >> producer) && producer == "aims";
}

void create_source_link(const fs::path &source, const fs::path &target)
{
    if (fs::exists(target) || fs::is_symlink(target))
    {
        if (fs::is_symlink(target) && fs::weakly_canonical(target) == fs::weakly_canonical(source))
        {
            return;
        }
        throw std::runtime_error("FHI-aims adapter target already exists: " + target.string());
    }
    fs::create_symlink(fs::absolute(source), target);
}

void validate_adapter_source(const fs::path &view, const fs::path &source)
{
    const fs::path marker = view / ".source_directory";
    if (fs::exists(marker))
    {
        std::ifstream input(marker);
        std::string recorded;
        std::getline(input, recorded);
        if (fs::path(recorded) != fs::weakly_canonical(source))
        {
            throw std::runtime_error(
                "the existing FHI-aims reader view belongs to another input directory: " +
                recorded);
        }
        return;
    }
    std::ofstream output(marker);
    if (!output)
    {
        throw std::runtime_error("cannot create FHI-aims adapter marker");
    }
    output << fs::weakly_canonical(source).string() << '\n';
}

std::string collective_error(MPI_Comm comm, const std::string &root_error)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int length = rank == 0 ? static_cast<int>(root_error.size()) : 0;
    MPI_Bcast(&length, 1, MPI_INT, 0, comm);
    std::string error(static_cast<std::size_t>(length), '\0');
    if (rank == 0)
    {
        error = root_error;
    }
    if (length != 0)
    {
        MPI_Bcast(error.data(), length, MPI_CHAR, 0, comm);
    }
    return error;
}

void install_velocity(const fs::path &source, const fs::path &view)
{
    const fs::path source_velocity = source / "velocity_matrix";
    const fs::path view_velocity = view / "velocity_matrix";
    if (fs::exists(view_velocity) || fs::is_symlink(view_velocity))
    {
        fs::remove(view_velocity);
    }

    if (!fs::is_regular_file(source_velocity))
    {
        throw std::runtime_error("FHI-aims input has no canonical velocity_matrix; run "
                                 "tools/Formats/aims_mommat_to_velocity.py AIMS_EXPORT_DIR first");
    }
    create_source_link(source_velocity, view_velocity);
}

// Names of all entries of the aims input directory, sorted, so that every
// MPI rank derives the same list and the same share of it.
std::vector<std::string> list_adapter_source_names(const fs::path &source)
{
    std::vector<std::string> adapter_source_names;
    for (const auto &entry : fs::directory_iterator(source))
    {
        adapter_source_names.push_back(entry.path().filename().string());
    }
    std::sort(adapter_source_names.begin(), adapter_source_names.end());
    return adapter_source_names;
}

// Link target -> source with one file-system request. An existing target is
// kept as it is, as before.
void link_adapter_source(const fs::path &source, const fs::path &target)
{
    std::error_code adapter_link_error;
    fs::create_symlink(fs::absolute(source), target, adapter_link_error);
    if (adapter_link_error && adapter_link_error != std::errc::file_exists)
    {
        throw std::runtime_error("cannot link FHI-aims input file " + source.string() + " as "
                                 + target.string() + ": " + adapter_link_error.message());
    }
}

// Collective: every rank throws if any rank failed.
void check_adapter_error(MPI_Comm comm, const std::string &adapter_rank_error)
{
    int adapter_rank_failed = adapter_rank_error.empty() ? 0 : 1;
    int adapter_any_failed = 0;
    MPI_Allreduce(&adapter_rank_failed, &adapter_any_failed, 1, MPI_INT, MPI_MAX, comm);
    if (adapter_any_failed == 0)
    {
        return;
    }
    if (!adapter_rank_error.empty())
    {
        throw std::runtime_error(adapter_rank_error);
    }
    throw std::runtime_error("the FHI-aims reader view could not be prepared on another MPI rank");
}

} // namespace

void resolve_input_format(InputParameters &options)
{
    if (options.input_format == "auto")
    {
        options.input_format = basis_identifies_aims(options.input_dir) ? "fhi_aims" : "librpa";
    }
    if (options.input_format == "fhi_aims" && !basis_identifies_aims(options.input_dir))
    {
        throw std::runtime_error(
            "input_format fhi_aims requires an aims producer tag in basis_out");
    }

    if (options.wavefunction_gauge == "auto")
    {
        // RI coefficients, KS coefficients, and momentum elements from
        // FHI-aims share one native band gauge.  An independent overlap gauge
        // would rotate degeneracies inconsistently with the optical operator.
        options.wavefunction_gauge = options.input_format == "fhi_aims" ? "native" : "first_k";
    }
}

fs::path prepare_fhi_aims_reader_view(MPI_Comm comm, const InputParameters &options,
                                      bool velocity_required)
{
    const fs::path source(options.input_dir);
    const fs::path view = fs::path(options.output_dir) / "fhi_aims_reader_view";
    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &mpi_size);
    std::string root_error;
    if (rank == 0)
    {
        try
        {
            fs::create_directories(view);
            validate_adapter_source(view, source);
        }
        catch (const std::exception &error)
        {
            root_error = error.what();
        }
    }
    const std::string view_error = collective_error(comm, root_error);
    if (!view_error.empty())
    {
        throw std::runtime_error(view_error);
    }

    // One link per input file. Each link is one request to the file system
    // (slow on a network file system), so the MPI ranks share the files:
    // rank r links the entries r, r + size, r + 2 size, ... of the sorted list.
    std::string adapter_rank_error;
    std::vector<std::string> adapter_source_names;
    try
    {
        adapter_source_names = list_adapter_source_names(source);
    }
    catch (const std::exception &error)
    {
        adapter_rank_error = error.what();
    }
    long long adapter_name_range[2] = {static_cast<long long>(adapter_source_names.size()),
                                       -static_cast<long long>(adapter_source_names.size())};
    long long adapter_name_range_max[2] = {0, 0};
    MPI_Allreduce(adapter_name_range, adapter_name_range_max, 2, MPI_LONG_LONG, MPI_MAX, comm);
    if (adapter_rank_error.empty() && adapter_name_range_max[0] != -adapter_name_range_max[1])
    {
        adapter_rank_error =
            "MPI ranks see different lists of files in " + source.string();
    }
    check_adapter_error(comm, adapter_rank_error);

    // Entries of this rank that are regular files.
    std::vector<std::string> adapter_rank_names;
    try
    {
        for (std::size_t adapter_name_index = static_cast<std::size_t>(rank);
             adapter_name_index < adapter_source_names.size();
             adapter_name_index += static_cast<std::size_t>(mpi_size))
        {
            const std::string &name = adapter_source_names[adapter_name_index];
            if (!fs::is_regular_file(source / name))
            {
                continue;
            }
            adapter_rank_names.push_back(name);
            // velocity_matrix is installed with explicit validation below.
            if (name == "velocity_matrix")
            {
                continue;
            }
            link_adapter_source(source / name, view / name);
        }
    }
    catch (const std::exception &error)
    {
        adapter_rank_error = error.what();
    }
    check_adapter_error(comm, adapter_rank_error);

    // After all plain links exist: coulomb_cut_* is also offered under the
    // name coulomb_unshrinked_cut_* that the reader looks for. A file that
    // already has that name in the input keeps it.
    try
    {
        constexpr const char *prefix = "coulomb_cut_";
        for (const std::string &name : adapter_rank_names)
        {
            if (name.rfind(prefix, 0) != 0)
            {
                continue;
            }
            link_adapter_source(source / name,
                                view / ("coulomb_unshrinked_cut_"
                                        + name.substr(std::char_traits<char>::length(prefix))));
        }
    }
    catch (const std::exception &error)
    {
        adapter_rank_error = error.what();
    }
    check_adapter_error(comm, adapter_rank_error);

    if (rank == 0)
    {
        try
        {
            // The reader requires velocity_matrix in the canonical storage convention.
            // Convert native aims output with tools/Formats/aims_mommat_to_velocity.py first.
            if (velocity_required) install_velocity(source, view);
        }
        catch (const std::exception &error)
        {
            root_error = error.what();
        }
    }
    const std::string error = collective_error(comm, root_error);
    if (!error.empty())
    {
        throw std::runtime_error(error);
    }
    MPI_Barrier(comm);
    return view;
}

} // namespace libbse
