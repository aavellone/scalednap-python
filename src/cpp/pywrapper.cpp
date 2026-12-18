// ***********************************************************************
// pywrapper.cpp — CPython C-API bridge for the persistence package.
//
// Mirrors rwrapper.cpp (R bindings) one-to-one: same core headers, same
// dispatch on H0/num_threads, same master-seed derivation (SplitMix64),
// same dual-form seed handling (int master seed vs digit-string exact
// 64-bit seed). No dependencies beyond Python.h and the C++20 core.
//
// Exposed as the private module `scalednap._core`; the public API with
// validation and docstrings lives in persistence/__init__.py.
// ***********************************************************************

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <cstdint>
#include <utility>
#include <cmath>
#include <tuple>
#include <algorithm>
#include <thread>
#include <optional>

#include "my_exception.h"
#include "core_random.h"
#include "grafi.h"
#include "community_measure.h"
#include "milano_algorithm.h"

namespace {

// ***********************************************
// RAII wrapper per Py_DECREF automatico
// (equivalente di RProtectGuard in rwrapper.h)
// ***********************************************

class PyRef {
    PyObject* obj_ = nullptr;
public:
    PyRef() = default;
    explicit PyRef(PyObject* o) : obj_(o) {}
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& other) noexcept : obj_(other.obj_) { other.obj_ = nullptr; }
    ~PyRef() { Py_XDECREF(obj_); }

    PyObject* get() const { return obj_; }
    explicit operator bool() const { return obj_ != nullptr; }
    /// Cede la ownership (per SET_ITEM che ruba il riferimento).
    PyObject* release() { PyObject* o = obj_; obj_ = nullptr; return o; }
};

// ***********************************************
// Conversioni sequenze Python -> vettori C++
// (il layer Python ha gia' validato e coartato i tipi)
// ***********************************************

std::vector<std::string> toStringVector(PyObject* seq_obj, const char* what) {
    PyObject* fast = PySequence_Fast(seq_obj, what);
    if (!fast) throw MyException(std::string(what) + ": expected a sequence");
    PyRef guard(fast);

    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);  // borrowed
        Py_ssize_t len = 0;
        const char* s = PyUnicode_AsUTF8AndSize(item, &len);
        if (!s) {
            PyErr_Clear();
            throw MyException(std::string(what) + ": all elements must be str");
        }
        out.emplace_back(s, static_cast<std::size_t>(len));
    }
    return out;
}

std::vector<double> toDoubleVector(PyObject* seq_obj, const char* what) {
    PyObject* fast = PySequence_Fast(seq_obj, what);
    if (!fast) throw MyException(std::string(what) + ": expected a sequence");
    PyRef guard(fast);

    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        const double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, i));
        if (v == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            throw MyException(std::string(what) + ": all elements must be numeric");
        }
        out.push_back(v);
    }
    return out;
}

std::vector<std::int64_t> toIntVector(PyObject* seq_obj, const char* what) {
    PyObject* fast = PySequence_Fast(seq_obj, what);
    if (!fast) throw MyException(std::string(what) + ": expected a sequence");
    PyRef guard(fast);

    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    std::vector<std::int64_t> out;
    out.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        const long long v = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
        if (v == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            throw MyException(std::string(what) + ": all elements must be int");
        }
        out.push_back(static_cast<std::int64_t>(v));
    }
    return out;
}

// ***********************************************
// Classe helper per gestire i dati del grafo
// (identica a GraphData in rwrapper.cpp, input gia' C++)
// ***********************************************

class GraphData {
public:
    std::vector<std::string> position_to_vertex;
    std::unordered_map<std::string, std::uint64_t> vertex_to_position;
    Milano::EdgeList edge_list;

    void buildVertexMaps(std::vector<std::string>&& names) {
        position_to_vertex = std::move(names);
        vertex_to_position.reserve(position_to_vertex.size());
        for (std::size_t k = 0; k < position_to_vertex.size(); ++k) {
            vertex_to_position.emplace(position_to_vertex[k],
                                       static_cast<std::uint64_t>(k));
        }
    }

    void loadEdgeList(const std::vector<std::string>& src,
                      const std::vector<std::string>& dst,
                      const std::vector<double>& weights) {
        if (src.size() != dst.size()) {
            throw MyException("Error edge list: source/target size mismatch");
        }
        edge_list.clear();
        edge_list.reserve(src.size());
        for (std::size_t k = 0; k < src.size(); ++k) {
            auto it1 = vertex_to_position.find(src[k]);
            auto it2 = vertex_to_position.find(dst[k]);
            if (it1 == vertex_to_position.end() || it2 == vertex_to_position.end()) {
                throw MyException("Vertex not found in vertex list");
            }
            edge_list.emplace_back(it1->second, it2->second, weights[k]);
        }
    }

    // Builds the graph and frees the edge list, which is no longer needed.
    Milano::UGraph buildGraph() {
        Milano::UGraph g(position_to_vertex.size(), edge_list);
        Milano::EdgeList().swap(edge_list);
        return g;
    }

    std::size_t vertexCount() const { return position_to_vertex.size(); }
};

// ***********************************************
// Helper per estrarre H0
// Ritorna: -1.0 se None (persistence probability)
//           0.0 se null-adjusted persistence (NAP)
//          >0.0 se scaled NAP (Scaled-NAP, sNAP_alpha, alpha = H0)
// ***********************************************

double extractH0(PyObject* h0_obj) {
    if (h0_obj == Py_None) return -1.0;
    const double v = PyFloat_AsDouble(h0_obj);
    if (v == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        throw MyException("H0 must be None or a number in [0, 1]");
    }
    return v;
}

// ***********************************************
// Convertitori Membership Python -> C++20 Partition
// (etichette 1-based, come nel package R)
// ***********************************************

std::vector<std::uint64_t> loadMembershipVector(PyObject* membership_obj,
                                                std::size_t expected_size) {
    if (membership_obj == Py_None) return {};

    auto values = toIntVector(membership_obj, "membership");
    if (values.size() != expected_size) {
        throw MyException("membership length (" + std::to_string(values.size()) +
                          ") does not match vertex count (" +
                          std::to_string(expected_size) + ")");
    }
    std::vector<std::uint64_t> membership(expected_size);
    for (std::size_t p = 0; p < expected_size; ++p) {
        membership[p] = static_cast<std::uint64_t>(values[p]);
    }
    return membership;
}

Milano::Partition buildInitialPartition(const std::vector<std::uint64_t>& membership) {
    if (membership.empty()) return {};

    std::uint64_t max_cluster_id = 0;
    for (auto c : membership) {
        if (c > 0 && (c - 1) > max_cluster_id) {
            max_cluster_id = c - 1;  // etichette 1-based
        }
    }
    Milano::Partition partition(max_cluster_id + 1);
    for (std::uint64_t k = 0; k < membership.size(); ++k) {
        if (membership[k] > 0) {
            partition[membership[k] - 1].push_back(k);
        }
    }
    return partition;
}

// ***********************************************
// Derivazione dei seed per i restart
// ***********************************************

// Rimescolamento dei bit (SplitMix64), identico a rwrapper.cpp e a
// execute_and_measure in main_utilities.h: a parita' di master seed i
// restart sono bit-identici tra CLI, binding R e binding Python.
std::uint64_t mix_seed(std::uint64_t s) {
    s += 0x9e3779b97f4a7c15;
    s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9;
    s = (s ^ (s >> 27)) * 0x94d049bb133111eb;
    return s ^ (s >> 31);
}

// ***********************************************
// Concept-Based Dispatcher
// ***********************************************

// Con num_threads > 1 moveNode richiede misure con WeightType = AtomicDouble
// (is_parallel_safe); con WeightType = double lancerebbe std::logic_error.
template <typename Callable>
decltype(auto) dispatch_measure(double h0, std::size_t num_threads, Callable&& func) {
    if (num_threads > 1) {
        if (h0 < 0.0) {
            Milano::PersistenceMeasure<Milano::AtomicDouble> m;
            return func(m);
        } else if (h0 == 0.0) {
            Milano::PersistenceModularityMeasure<Milano::AtomicDouble> m;
            return func(m);
        } else {
            Milano::PersistenceModularityDensityMeasure<Milano::AtomicDouble> m(h0);
            return func(m);
        }
    } else {
        // Argomenti template espliciti: MSVC non deduce via CTAD dal default
        // template argument con costruttore senza argomenti (errore C3538);
        // clang/gcc lo accettano, ma <double> e' portabile ovunque.
        if (h0 < 0.0) {
            Milano::PersistenceMeasure<double> m;
            return func(m);
        } else if (h0 == 0.0) {
            Milano::PersistenceModularityMeasure<double> m;
            return func(m);
        } else {
            Milano::PersistenceModularityDensityMeasure<double> m(h0);
            return func(m);
        }
    }
}

// ***********************************************
// Costruzione dict risultato (helper)
// ***********************************************

/// Inserisce `value` (di cui prende la ownership) in `dict[key]`.
/// Ritorna false e rilascia il valore in caso di errore.
bool dictSetSteal(PyObject* dict, const char* key, PyObject* value) {
    if (!value) return false;
    const int rc = PyDict_SetItemString(dict, key, value);  // non ruba: incrementa
    Py_DECREF(value);
    return rc == 0;
}

PyObject* toPyIntList(const std::vector<std::int64_t>& values) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (!list) return nullptr;
    for (std::size_t i = 0; i < values.size(); ++i) {
        PyObject* v = PyLong_FromLongLong(values[i]);
        if (!v) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), v);  // ruba il rif.
    }
    return list;
}

PyObject* toPyFloatList(const std::vector<double>& values) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (!list) return nullptr;
    for (std::size_t i = 0; i < values.size(); ++i) {
        PyObject* v = PyFloat_FromDouble(values[i]);
        if (!v) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), v);
    }
    return list;
}

}  // namespace

// ***********************************************
// MAIN PYTHON-EXPORTS
// ***********************************************

extern "C" {

// global_persistence(vertex, edge_src, edge_dst, weights, membership, h0)
//   -> {"score": float, "clusters_value": [float]}
static PyObject* py_global_persistence(PyObject*, PyObject* args) {
    PyObject *vertex_o, *edge_src_o, *edge_dst_o, *weights_o, *membership_o, *h0_o;
    if (!PyArg_ParseTuple(args, "OOOOOO", &vertex_o, &edge_src_o, &edge_dst_o,
                          &weights_o, &membership_o, &h0_o)) {
        return nullptr;
    }

    try {
        // ── FASE 1: dati C++ dai dati Python ─────────────────────────
        GraphData data;
        data.buildVertexMaps(toStringVector(vertex_o, "vertex"));
        data.loadEdgeList(toStringVector(edge_src_o, "edge_list"),
                          toStringVector(edge_dst_o, "edge_list"),
                          toDoubleVector(weights_o, "weights"));

        Milano::UGraph grafo = data.buildGraph();
        auto membership_vec = loadMembershipVector(membership_o, data.vertexCount());
        Milano::Partition partition = buildInitialPartition(membership_vec);
        const double h0 = extractH0(h0_o);

        // ── FASE 2: calcolo C++ puro ─────────────────────────────────
        auto [total_value, cluster_values] = dispatch_measure(h0, 1, [&](auto& measure) {
            measure.init_graph(grafo);

            std::vector<double> scores(partition.size());
            double tv = 0.0;
            for (std::size_t i = 0; i < partition.size(); ++i) {
                double s = measure.localScore(grafo, partition[i]);
                scores[i] = s;
                if (std::isfinite(s)) tv += s;
            }
            return std::make_pair(tv, std::move(scores));
        });

        // ── FASE 3: risultato Python ─────────────────────────────────
        PyRef result(PyDict_New());
        if (!result) return nullptr;
        if (!dictSetSteal(result.get(), "score", PyFloat_FromDouble(total_value)) ||
            !dictSetSteal(result.get(), "clusters_value", toPyFloatList(cluster_values))) {
            return nullptr;
        }
        return result.release();

    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_ValueError, ex.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "C++ exception (unknown reason)");
        return nullptr;
    }
}

// local_persistence(vertex, edge_src, edge_dst, weights, cluster, h0) -> float
static PyObject* py_local_persistence(PyObject*, PyObject* args) {
    PyObject *vertex_o, *edge_src_o, *edge_dst_o, *weights_o, *cluster_o, *h0_o;
    if (!PyArg_ParseTuple(args, "OOOOOO", &vertex_o, &edge_src_o, &edge_dst_o,
                          &weights_o, &cluster_o, &h0_o)) {
        return nullptr;
    }

    try {
        GraphData data;
        data.buildVertexMaps(toStringVector(vertex_o, "vertex"));
        data.loadEdgeList(toStringVector(edge_src_o, "edge_list"),
                          toStringVector(edge_dst_o, "edge_list"),
                          toDoubleVector(weights_o, "weights"));

        Milano::UGraph grafo = data.buildGraph();

        const auto incidence = toIntVector(cluster_o, "cluster");
        std::vector<std::uint64_t> target_cluster;
        target_cluster.reserve(incidence.size());
        for (std::size_t p = 0; p < incidence.size(); ++p) {
            if (incidence[p] == 1) {
                target_cluster.push_back(static_cast<std::uint64_t>(p));
            }
        }

        const double h0 = extractH0(h0_o);

        double s = dispatch_measure(h0, 1, [&](auto& measure) {
            measure.init_graph(grafo);
            return measure.localScore(grafo, target_cluster);
        });

        return PyFloat_FromDouble(s);

    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_ValueError, ex.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "C++ exception (unknown reason)");
        return nullptr;
    }
}

// cluster_milano(vertex, edge_src, edge_dst, weights, membership, h0, seed,
//                n_restarts, tol, max_level, num_threads, collect_stats)
//   -> {"membership": [int], "score": float, "clusters_value": [float]|None,
//       "iterations": [int], "seed": int|None, "winning_restart": int,
//       "seed_winning": str, "levels_per_iteration": [int]}
static PyObject* py_cluster_milano(PyObject*, PyObject* args) {
    PyObject *vertex_o, *edge_src_o, *edge_dst_o, *weights_o, *membership_o,
             *h0_o, *seed_o, *n_restarts_o, *tol_o, *max_level_o,
             *num_threads_o, *collect_stats_o;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOO", &vertex_o, &edge_src_o,
                          &edge_dst_o, &weights_o, &membership_o, &h0_o,
                          &seed_o, &n_restarts_o, &tol_o, &max_level_o,
                          &num_threads_o, &collect_stats_o)) {
        return nullptr;
    }

    // Risultati del calcolo, riempiti con il GIL rilasciato.
    std::optional<Milano::MilanoResult> milano_res;
    double best_value = 0.0;
    bool direct_seed = false;
    std::uint64_t master_seed = 0;
    std::vector<std::uint64_t> seeds;
    std::size_t vertex_size = 0;
    bool collect_stats = false;

    try {
        // ── FASE 1: dati C++ (sotto GIL) ─────────────────────────────
        GraphData data;
        data.buildVertexMaps(toStringVector(vertex_o, "vertex"));
        data.loadEdgeList(toStringVector(edge_src_o, "edge_list"),
                          toStringVector(edge_dst_o, "edge_list"),
                          toDoubleVector(weights_o, "weights"));
        vertex_size = data.vertexCount();

        Milano::UGraph grafo = data.buildGraph();
        // Initial partition passed to Milano as the unified membership vector
        // (1-based -> 0-based; empty means singletons). No Partition build.
        std::vector<std::uint64_t> start_membership =
            loadMembershipVector(membership_o, vertex_size);
        for (auto& c : start_membership) c = (c > 0) ? c - 1 : 0;

        // n_restarts: numero di restart indipendenti (default 1).
        std::size_t n_restarts = 1;
        if (n_restarts_o != Py_None) {
            const long long nr = PyLong_AsLongLong(n_restarts_o);
            if (nr == -1 && PyErr_Occurred()) {
                PyErr_Clear();
                throw MyException("n_restarts must be a positive integer");
            }
            if (nr < 1) {
                throw MyException("n_restarts must be a positive integer, got " +
                                  std::to_string(nr));
            }
            n_restarts = static_cast<std::size_t>(nr);
        }

        // Seed: due forme.
        //  - int (MASTER seed): None o 0 = casuale; > 0 = riproducibile.
        //    I seed dei restart sono derivati con mix_seed(master + i),
        //    bit-identici alla CLI e al package R.
        //  - str di cifre (seed DIRETTO a 64 bit, es. il campo seed_winning
        //    di un run precedente): usato cosi' com'e', senza derivazione.
        //    Identifica un singolo restart esatto: richiede n_restarts = 1.
        std::uint64_t direct_value = 0;
        if (seed_o != Py_None) {
            if (PyUnicode_Check(seed_o)) {
                Py_ssize_t len = 0;
                const char* cs = PyUnicode_AsUTF8AndSize(seed_o, &len);
                if (!cs) return nullptr;
                const std::string s(cs, static_cast<std::size_t>(len));
                if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) {
                    throw MyException("character seed must contain only digits, got '" + s + "'");
                }
                try {
                    std::size_t pos = 0;
                    direct_value = std::stoull(s, &pos);
                    if (pos != s.size()) throw std::invalid_argument(s);
                } catch (const std::exception&) {
                    throw MyException("character seed out of range for 64-bit unsigned: '" + s + "'");
                }
                direct_seed = true;
            } else {
                const unsigned long long v = PyLong_AsUnsignedLongLong(seed_o);
                if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
                    PyErr_Clear();
                    throw MyException("seed must be a non-negative integer or a digit string");
                }
                master_seed = static_cast<std::uint64_t>(v);
            }
        }

        if (direct_seed) {
            if (n_restarts != 1) {
                throw MyException("a character seed identifies a single exact restart: "
                                  "n_restarts must be 1 (got " + std::to_string(n_restarts) +
                                  "). Use a numeric master seed for multi-restart.");
            }
            seeds.push_back(direct_value);
        } else {
            if (master_seed == 0) {
                master_seed = core::Random::Shared()
                              .NextInt(1, 0x7FFFFFFF);
            }
            // Derivazione deterministica dal master seed (stessa logica
            // di execute_and_measure a singola replica).
            seeds.resize(n_restarts);
            for (std::size_t i = 0; i < n_restarts; ++i) {
                seeds[i] = mix_seed(master_seed + i);
            }
        }

        // Threshold: 0 (strict improvement) se None, esplicito altrimenti.
        double threshold = 0.0;
        if (tol_o != Py_None) {
            threshold = PyFloat_AsDouble(tol_o);
            if (threshold == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                throw MyException("tol must be a number >= 0 or None");
            }
            if (!(threshold >= 0.0) || !std::isfinite(threshold))
                throw MyException("tol must be a number >= 0 or None");
        }

        // max_level: 0 = illimitato.
        std::uint64_t max_level = 0;
        if (max_level_o != Py_None) {
            const long long ml = PyLong_AsLongLong(max_level_o);
            if (ml == -1 && PyErr_Occurred()) {
                PyErr_Clear();
                throw MyException("max_level must be a non-negative integer");
            }
            max_level = static_cast<std::uint64_t>(ml < 0 ? 0 : ml);
        }

        // num_threads: 1 = sequenziale (default), >1 = Hogwild!
        // Clamp a [1, hardware_concurrency] per valori assurdi.
        std::size_t num_threads = 1;
        if (num_threads_o != Py_None) {
            const long long nt = PyLong_AsLongLong(num_threads_o);
            if (nt == -1 && PyErr_Occurred()) {
                PyErr_Clear();
                throw MyException("num_threads must be a positive integer");
            }
            num_threads = (nt < 1) ? 1 : static_cast<std::size_t>(nt);
            const std::size_t hw = std::thread::hardware_concurrency();
            if (hw > 0 && num_threads > hw) num_threads = hw;
        }

        // collect_stats: se True ritorna anche gli score per cluster.
        collect_stats = PyObject_IsTrue(collect_stats_o) == 1;

        const double h0 = extractH0(h0_o);

        // ── FASE 2: algoritmo (GIL rilasciato) ───────────────────────
        std::string compute_error;
        Py_BEGIN_ALLOW_THREADS
        try {
            auto [res, bv] = dispatch_measure(h0, num_threads, [&](auto& measure) {
                Milano::MilanoResult r = Milano::milano_communities(
                    grafo, measure, start_membership, threshold, max_level,
                    collect_stats, seeds, num_threads);
                // Con collect_stats gli score per cluster sono gia' calcolati:
                // il globale e' la loro somma (stessa semantica di globalScore).
                double v = 0.0;
                if (collect_stats) {
                    for (double s : r.cluster_scores) {
                        if (std::isfinite(s)) v += s;
                    }
                } else {
                    v = measure.globalScore(grafo, r.communities);
                }
                return std::make_pair(std::move(r), v);
            });
            milano_res = std::move(res);
            best_value = bv;
        } catch (const std::exception& ex) {
            compute_error = ex.what();
        } catch (...) {
            compute_error = "C++ exception (unknown reason)";
        }
        Py_END_ALLOW_THREADS
        if (!compute_error.empty()) throw MyException(compute_error);

    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_ValueError, ex.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "C++ exception (unknown reason)");
        return nullptr;
    }

    // ── FASE 3: risultato Python (sotto GIL) ─────────────────────────
    std::vector<std::int64_t> membership_out(vertex_size, 0);
    std::int64_t label = 1;
    for (const auto& comm : milano_res->communities) {
        if (comm.empty()) continue;
        for (auto v : comm) membership_out[v] = label;
        ++label;
    }

    std::vector<std::int64_t> iterations_out;
    iterations_out.reserve(milano_res->move_node_iterations.size());
    for (auto it : milano_res->move_node_iterations) {
        iterations_out.push_back(static_cast<std::int64_t>(it));
    }

    // Chiamate di moveNode (livelli) di ciascuna iterazione del punto fisso.
    std::vector<std::int64_t> levels_out;
    levels_out.reserve(milano_res->levels_per_iteration.size());
    for (auto it : milano_res->levels_per_iteration) {
        levels_out.push_back(static_cast<std::int64_t>(it));
    }

    // Indice (1-based) del restart che ha prodotto la partizione vincente.
    std::int64_t winning_restart = 0;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        if (seeds[i] == milano_res->winning_seed) {
            winning_restart = static_cast<std::int64_t>(i) + 1;
            break;
        }
    }

    PyRef result(PyDict_New());
    if (!result) return nullptr;

    if (!dictSetSteal(result.get(), "membership", toPyIntList(membership_out)) ||
        !dictSetSteal(result.get(), "score", PyFloat_FromDouble(best_value))) {
        return nullptr;
    }

    // Score per cluster (solo con collect_stats, altrimenti None).
    if (collect_stats) {
        if (!dictSetSteal(result.get(), "clusters_value",
                          toPyFloatList(milano_res->cluster_scores))) {
            return nullptr;
        }
    } else {
        if (PyDict_SetItemString(result.get(), "clusters_value", Py_None) != 0) {
            return nullptr;
        }
    }

    if (!dictSetSteal(result.get(), "iterations", toPyIntList(iterations_out))) {
        return nullptr;
    }

    // "seed" e' il MASTER seed: e' l'handle di riproducibilita' (stesso seed
    // + n_restarts -> stesso identico risultato). "seed_winning" e' il seed
    // effettivo (64 bit, derivato con mix_seed) usato dal restart vincente:
    // e' restituito come str, riutilizzabile identico tra Python, R e CLI, e
    // puo' essere ripassato direttamente come seed per riprodurre quel
    // singolo restart. Con seed diretto non esiste un master: "seed" e' None.
    if (direct_seed) {
        if (PyDict_SetItemString(result.get(), "seed", Py_None) != 0) return nullptr;
    } else {
        if (!dictSetSteal(result.get(), "seed",
                          PyLong_FromUnsignedLongLong(master_seed))) {
            return nullptr;
        }
    }

    if (!dictSetSteal(result.get(), "winning_restart",
                      PyLong_FromLongLong(winning_restart))) {
        return nullptr;
    }

    const std::string winning_str = std::to_string(milano_res->winning_seed);
    if (!dictSetSteal(result.get(), "seed_winning",
                      PyUnicode_FromStringAndSize(winning_str.c_str(),
                                                  static_cast<Py_ssize_t>(winning_str.size())))) {
        return nullptr;
    }

    if (!dictSetSteal(result.get(), "levels_per_iteration", toPyIntList(levels_out))) {
        return nullptr;
    }

    return result.release();
}

}  // extern "C"

// ***********************************************
// Registrazione modulo
// ***********************************************

static PyMethodDef core_methods[] = {
    {"cluster_milano", py_cluster_milano, METH_VARARGS,
     "Low-level binding: see scalednap.cluster_milano."},
    {"global_persistence", py_global_persistence, METH_VARARGS,
     "Low-level binding: see scalednap.global_persistence."},
    {"local_persistence", py_local_persistence, METH_VARARGS,
     "Low-level binding: see scalednap.local_persistence."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT,
    "scalednap._core",
    "C++ core bindings for the persistence package (Milano algorithm).",
    -1,
    core_methods,
    nullptr, nullptr, nullptr, nullptr
};

PyMODINIT_FUNC PyInit__core(void) {
    return PyModule_Create(&core_module);
}
