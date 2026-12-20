"""Run real Si fixtures against frozen references; never regenerate references in CI."""
from pathlib import Path
import ast
import pprint
import tomllib
import argparse
import hashlib
import tarfile
import time
import numpy as np
from compare_outputs import compare_directories, compare_eigenpairs, read_eigenpairs
from run_case import run_bse, screening_to_cache
from si222_symmetry import restore_and_check_symmetry, dielectric_spectrum

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / 'physical_testcases/si222'


def extract_verified(archive_name, destination):
    archive_path = FIXTURE_ROOT / archive_name
    expected = ast.literal_eval((FIXTURE_ROOT / 'archives.txt').read_text())[archive_name]
    with archive_path.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Fixture checksum mismatch: {archive_name}')
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            relative = Path(member.name)
            if relative.is_absolute() or '..' in relative.parts or not member.isfile():
                raise ValueError(f'Invalid archive member: {member.name}')
        archive.extractall(destination, filter='data')


def restore_screening(fixture, directory="screening"):
    for compact_path in (fixture / directory).glob("periodic_gw_*.npz"):
        with np.load(compact_path, allow_pickle=False) as screening_archive:
            screening_entries = screening_archive['entries']
            screening_header = '\n'.join(str(line) for line in screening_archive['header'])
        output_path = compact_path.with_suffix('.dat')
        np.savetxt(output_path, screening_entries,
                   fmt=['%d', '%.17e', '%d', '%d', '%.17e', '%.17e'],
                   header=screening_header, comments='')
        if not np.array_equal(screening_entries, np.loadtxt(output_path)):
            raise ValueError('Screening text/binary roundtrip changed float64 entries')


def options_for(fixture, definition):
    options = {
        'input_dir': str(fixture / 'electronic'), 'input_format': 'fhi_aims',
        'qp_data': str(fixture / 'energy_qp'), 'qp_format': 'energy_qp',
        'screened_dir': str(fixture / 'screening'), 'output_dir': 'libbse.d',
        'nocc': '2', 'nvirt': '2', 'bse_nstates': '-1', 'bse_solver': 'elpa',
        'bse_spin_types': 'singlet', 'bse_tda': 'tda',
        'bse_use_fine_kgrid': '0',
        'wavefunction_gauge': 'native', 'chi0_coulomb_metric': 'full',
        'bse_memory_optimized': 'true', 'bse_ri_batch_blocks': '1',
        'bse_w_boundary_average': 'false', 'bse_plasma_energy_ev': '0',
        'out_bse_eigenvectors': 'true', 'out_screening_matrices': 'true',
        'spectrum_broadening_ev': '0.10', 'spectrum_energy_step_ev': '0.02',
        'spectrum_energy_min_ev': '0', 'spectrum_energy_max_ev': '12',
    }
    options.update(definition['options'])
    return options


def print_eigenstate_matches(title, eigenpair_metrics):
    print(f'\nEigenstate comparison: {title}', flush=True)
    print('Nondegenerate: Match = normalized |<reference|candidate>|^2.', flush=True)
    print('Degenerate: Match = smallest squared singular overlap of the two subspaces;', flush=True)
    print('the same group score is repeated for its members, not individual state overlaps.', flush=True)
    print(f"Degeneracy grouping: {eigenpair_metrics['degeneracy_eV']:.1e} eV; "
          f"energy tolerance: {eigenpair_metrics['energy_atol_eV']:.1e} eV.", flush=True)
    print(' State    E_ref (eV)    E_test (eV)       Delta (eV)       Match (%)    sin(theta)   Group', flush=True)
    for state in eigenpair_metrics['states']:
        group = str(state['group_first']) if state['group_first'] == state['group_last'] else f"{state['group_first']}-{state['group_last']}"
        print(f"{state['state']:6d} {state['reference_energy_eV']:13.8f} "
              f"{state['candidate_energy_eV']:14.8f} {state['energy_difference_eV']:+16.7e} "
              f"{100*state['match_squared']:15.9f} {state['subspace_sine']:13.5e}   {group}", flush=True)
    print(f"Eigenpair check: {'PASS' if eigenpair_metrics['pass'] else 'FAIL'}; "
          f"max |Delta E| = {eigenpair_metrics['max_energy_error_eV']:.7e} eV", flush=True)


RY_TO_EV = 13.605693122994


def read_bse_matrix(output, matrix_name, spin_type, dimension):
    """Assemble one out_bse_ab matrix from the per-rank files; every element must appear once."""
    bse_matrix_paths = sorted(output.glob(f'BSE_{matrix_name}_{spin_type}_*.dat'))
    if not bse_matrix_paths:
        raise ValueError(f'out_bse_ab wrote no BSE_{matrix_name}_{spin_type}_*.dat files')
    bse_matrix_assembled = np.zeros((dimension, dimension), dtype=complex)
    bse_matrix_element_count = np.zeros((dimension, dimension), dtype=int)
    for bse_matrix_path in bse_matrix_paths:
        bse_matrix_rows = np.loadtxt(bse_matrix_path, comments='#', ndmin=2)
        bse_matrix_row_index = bse_matrix_rows[:, 0].astype(int)
        bse_matrix_column_index = bse_matrix_rows[:, 1].astype(int)
        bse_matrix_assembled[bse_matrix_row_index, bse_matrix_column_index] = (
            bse_matrix_rows[:, 2] + 1j * bse_matrix_rows[:, 3])
        np.add.at(bse_matrix_element_count, (bse_matrix_row_index, bse_matrix_column_index), 1)
    if not np.all(bse_matrix_element_count == 1):
        raise ValueError(f'BSE_{matrix_name} files do not cover every element exactly once')
    return bse_matrix_assembled, len(bse_matrix_paths)


def check_bse_ab_output(output, dimension, ranks):
    """Rebuild A and B from the out_bse_ab files and re-solve them with numpy (energies in Ry)."""
    bse_a_matrix, bse_a_file_count = read_bse_matrix(output, 'A', 'singlet', dimension)
    bse_b_matrix, bse_b_file_count = read_bse_matrix(output, 'B', 'singlet', dimension)
    if bse_a_file_count != ranks or bse_b_file_count != ranks:
        raise ValueError('out_bse_ab must write one A and one B file per MPI rank')
    bse_a_hermitian_error = float(np.max(np.abs(bse_a_matrix - bse_a_matrix.conj().T)))
    bse_b_symmetric_error = float(np.max(np.abs(bse_b_matrix - bse_b_matrix.T)))

    # TDA: A X = E X, compared with Excitation_Energy_singlet.dat
    bse_tda_energies_numpy = np.linalg.eigvalsh(0.5 * (bse_a_matrix + bse_a_matrix.conj().T))
    bse_tda_energies_libbse = np.loadtxt(output / 'Excitation_Energy_singlet.dat', ndmin=1)
    bse_tda_energy_error_ev = float(np.max(np.abs(
        np.sort(bse_tda_energies_numpy) - np.sort(bse_tda_energies_libbse))) * RY_TO_EV)

    # Full BSE: [[A, B], [-B^*, -A^*]] (X, Y) = E (X, Y); keep the positive half
    bse_full_hamiltonian = np.block([[bse_a_matrix, bse_b_matrix],
                                     [-bse_b_matrix.conj(), -bse_a_matrix.conj()]])
    bse_full_eigenvalues_numpy = np.linalg.eigvals(bse_full_hamiltonian)
    bse_full_energies_numpy = np.sort(bse_full_eigenvalues_numpy.real)[dimension:]
    bse_full_imaginary_part = float(np.max(np.abs(bse_full_eigenvalues_numpy.imag)))
    bse_full_energies_libbse = np.loadtxt(output / 'Excitation_Energy_full_singlet.dat', ndmin=1)
    bse_full_energy_error_ev = float(np.max(np.abs(
        bse_full_energies_numpy - np.sort(bse_full_energies_libbse))) * RY_TO_EV)

    bse_ab_metrics = {
        'A_hermitian_max_error_Ry': bse_a_hermitian_error,
        'B_symmetric_max_error_Ry': bse_b_symmetric_error,
        'tda_energy_max_error_eV': bse_tda_energy_error_ev,
        'full_energy_max_error_eV': bse_full_energy_error_ev,
        'full_eigenvalue_max_imaginary_Ry': bse_full_imaginary_part,
    }
    bse_ab_metrics['pass'] = (bse_a_hermitian_error <= 1e-6 and bse_b_symmetric_error <= 1e-6
                              and bse_tda_energy_error_ev <= 1e-6
                              and bse_full_energy_error_ev <= 1e-6)
    print('out_bse_ab check: ' + ('PASS' if bse_ab_metrics['pass'] else 'FAIL'), bse_ab_metrics, flush=True)
    return bse_ab_metrics


def check_finite_q(executable, work):
    """Validate a nonvertical ELPA run without any optical input or output."""
    fixture = work / 'fixture'
    (fixture / 'electronic/velocity_matrix').unlink(missing_ok=True)
    options = options_for(fixture, {'options': {
        'bse_q': '1/2 0 0', 'screened_format': 'fhi_aims_w',
        'bse_spin_types': 'singlet triplet ipa', 'out_bse_ab': 'true',
        'bse_ri_batch_blocks': '3'}})
    del options['bse_tda']  # finite Q defaults to TDA
    reference = {}
    for ranks in (1, 2):
        case = work / f'mpi{ranks}'
        options['out_bse_eigenvectors'] = 'true' if ranks == 1 else 'false'
        run_bse(executable, case, options, ranks)
        output = case / 'libbse.d'
        if any(output.glob('spectrum_*')) or any(output.glob('oscillator_strength_*')):
            raise ValueError('finite Q produced a vertical optical observable')
        k = np.arange(8)
        np.testing.assert_array_equal(np.loadtxt(output / 'exciton_momentum.dat'),
                                      np.column_stack((k, (k + 4) % 8)))
        for spin in ('singlet', 'triplet', 'ipa'):
            a, count = read_bse_matrix(output, 'A', spin, 32)
            if count != ranks:
                raise ValueError('wrong number of distributed A files')
            np.testing.assert_allclose(a, a.conj().T, atol=1e-10, rtol=0)
            energies = np.loadtxt(output / f'Excitation_Energy_{spin}.dat')
            np.testing.assert_allclose(energies, np.linalg.eigvalsh(a), atol=1e-8, rtol=0)
            if ranks == 1:
                reference[spin] = a
            else:
                np.testing.assert_allclose(a, reference[spin], atol=1e-10, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--case', required=True)
    args = parser.parse_args()
    work = (args.work / (args.case + '_' + str(time.time_ns()))).resolve()
    work.mkdir(parents=True)
    extract_verified('inputs.tar.xz', work / 'fixture')
    restore_screening(work / 'fixture')
    if args.case == 'finite_q':
        return check_finite_q(args.executable.resolve(), work)
    definition = tomllib.loads((FIXTURE_ROOT / 'cases.toml').read_text())[args.case]
    extract_verified('references.tar.gz', work / 'references')
    symmetry_metrics = None
    if definition.get('w_all_symmetry', False):
        extract_verified('w_all_symmetry.tar.xz', work / 'fixture')
        restore_screening(work / 'fixture', 'screening_all')
        symmetry_metrics = restore_and_check_symmetry(work / 'fixture')
    options = options_for(work / 'fixture', definition)
    if symmetry_metrics is not None:
        options['screened_dir'] = str(work / 'fixture/screening_all')
    run_bse(args.executable.resolve(), work / 'candidate', options, definition['ranks'])
    output = work / 'candidate/libbse.d'
    reference = work / 'references' / definition['reference']
    requires_screening = 'chi0' in options['screened_format']
    metrics = compare_directories(reference, output, requires_screening)
    print_eigenstate_matches(args.case + ' vs frozen reference', metrics['eigenpairs'])
    energies, amplitudes = read_eigenpairs(output)
    dimension = 8 * int(options['nocc']) * int(options['nvirt'])
    if len(energies) != dimension or amplitudes.shape != (dimension, dimension):
        raise ValueError('Eigenpair dimensions do not match the selected band window')
    reference_spectrum = np.loadtxt(reference / 'spectrum_singlet_tda.dat')
    candidate_spectrum = np.loadtxt(output / 'spectrum_singlet_tda.dat')
    if reference_spectrum.shape != candidate_spectrum.shape or not np.isfinite(candidate_spectrum).all():
        raise ValueError('Invalid spectrum dimensions or entries')
    if not np.allclose(reference_spectrum[:, 0], candidate_spectrum[:, 0], rtol=0, atol=1e-12):
        raise ValueError('Spectrum energy grid differs')
    spectrum_error = float(np.linalg.norm(candidate_spectrum[:, 1:] - reference_spectrum[:, 1:]) /
                           max(np.linalg.norm(reference_spectrum[:, 1:]), 1e-30))
    metrics['spectrum_relative_error'] = spectrum_error
    metrics['pass'] &= spectrum_error <= 2e-5
    if options.get('out_bse_ab', 'false').lower() in ('1', 't', 'true', '.true.', 'yes'):
        metrics['bse_ab'] = check_bse_ab_output(output, dimension, definition['ranks'])
        metrics['pass'] &= metrics['bse_ab']['pass']
    if symmetry_metrics is not None:
        geometry_path = work / 'fixture/provenance/gw/geometry.in'
        # The old archive has eigenpairs and a broadened spectrum, but no per-state
        # momentum strengths. Reuse the full-W input to provide the dielectric reference.
        full_w_options = dict(options)
        full_w_options['screened_dir'] = str(work / 'fixture/screening')
        run_bse(args.executable.resolve(), work / 'full_w', full_w_options, definition['ranks'])
        full_w_output = work / 'full_w/libbse.d'
        full_w_metrics = compare_directories(reference, full_w_output)
        full_w_spectrum = np.loadtxt(full_w_output / 'spectrum_singlet_tda.dat')
        if full_w_spectrum.shape != reference_spectrum.shape or not np.isfinite(full_w_spectrum).all():
            raise ValueError('Invalid full-W reference spectrum')
        if not np.allclose(full_w_spectrum[:, 0], reference_spectrum[:, 0], rtol=0, atol=1e-12):
            raise ValueError('Full-W reference energy grid differs')
        full_w_spectrum_error = float(np.linalg.norm(full_w_spectrum[:, 1:] - reference_spectrum[:, 1:])
                                      / max(np.linalg.norm(reference_spectrum[:, 1:]), 1e-30))
        full_w_metrics['spectrum_relative_error'] = full_w_spectrum_error
        full_w_metrics['pass'] &= full_w_spectrum_error <= 2e-5
        metrics['full_w_reference'] = full_w_metrics
        metrics['pass'] &= full_w_metrics['pass']
        photon_ev, reference_dielectric = dielectric_spectrum(full_w_output, geometry_path)
        _, candidate_dielectric = dielectric_spectrum(output, geometry_path)
        dielectric_norms = np.linalg.norm(reference_dielectric, axis=0)
        if np.any(dielectric_norms <= 0):
            raise ValueError('Zero reference dielectric spectrum')
        dielectric_errors = np.linalg.norm(candidate_dielectric - reference_dielectric, axis=0) / dielectric_norms
        symmetry_metrics['dielectric_relative_error_xyz'] = dielectric_errors.tolist()
        symmetry_metrics['dielectric_relative_tolerance'] = 2e-5
        metrics['w_all_symmetry'] = symmetry_metrics
        metrics['pass'] &= bool(np.all(dielectric_errors <= 2e-5))
        np.savetxt(work / 'dielectric_comparison.dat',
                   np.column_stack((photon_ev, reference_dielectric, candidate_dielectric)),
                   header='energy_eV ref_eps2_x ref_eps2_y ref_eps2_z all_eps2_x all_eps2_y all_eps2_z')
    if requires_screening:
        replay = screening_to_cache(output, work / 'replay_W', float(options['bse_plasma_energy_ev']))
        replay_options = dict(options)
        replay_options.update({'screened_format': replay['format'], 'screened_dir': str(work / 'replay_W'),
                               'bse_plasma_energy_ev': '0', 'out_screening_matrices': 'false'})
        run_bse(args.executable.resolve(), work / 'replay', replay_options, definition['ranks'])
        replay_energies, replay_amplitudes = read_eigenpairs(work / 'replay/libbse.d')
        metrics['W_replay'] = compare_eigenpairs(energies, amplitudes, replay_energies, replay_amplitudes)
        metrics['pass'] &= metrics['W_replay']['pass']
        print_eigenstate_matches('W replay vs chi0/dynamic path', metrics['W_replay'])
    (work / 'comparison.txt').write_text(pprint.pformat(metrics) + '\n')
    summary_metrics = dict(metrics)
    for key in ('eigenpairs', 'W_replay'):
        if key in summary_metrics:
            summary_metrics[key] = {name: value for name, value in metrics[key].items() if name != 'states'}
    print(pprint.pformat({'case': args.case, 'work': str(work), **summary_metrics}))
    return 0 if metrics['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
