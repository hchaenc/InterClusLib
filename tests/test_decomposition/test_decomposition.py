import numpy as np
import pytest
import itertools

from interClusLib.IntervalData import IntervalData
from interClusLib.decomposition import IntervalPCA, distance_embedding, classical_mds, stress1

# ------------------------------------------------------------------ reference values from R's RSDA
# R 4.4.1, RSDA 3.2.5. The data are 22 random rows aggregated into 11 interval-valued concepts with
# classic.to.sym (set.seed(2)); concepts with one row give degenerate intervals (16 bounds here).
# RSDA_CENTERS = sym.pca(x, "centers"), RSDA_TOPS = sym.pca(x, "tops"); columns: min/max of each component.
RSDA_DATA = np.array([
    [-2.45170638784613, 2.09081920524915, -3.93175648289465, -0.181688470401518, 0.533543303376064, 0.978884799173102, 0.0549417443640038, 2.69661664763901],
    [0.792203270299649, 1.95465164222325, -1.67657429520409, 3.98184087116063, 0.562836518744007, 0.919276255881414, 0.0311675016907692, 0.273132995039496],
    [0.289636710177348, 0.477237302613617, -0.368322903102523, 4.13260271146248, 0.0228124498389661, 0.335945603903383, 0.861407089936447, 0.880699172573996],
    [-1.72597977914603, -1.72597977914603, 2.27845960546817, 2.27845960546817, 0.399517551530153, 0.399517551530153, 1.09073422006787, 1.09073422006787],
    [-2.31106908460517, -2.31106908460517, -1.80516895952738, -1.80516895952738, 0.952700236812234, 0.952700236812234, 1.81392044379356, 1.81392044379356],
    [-0.776675273979758, 0.878604580921265, -2.39753553061482, -0.493025134667031, 0.0368684707209468, 0.817796719493344, 0.258939654100686, 0.834884023251844],
    [0.738938603762125, 1.076164353812, -2.09514525398996, -1.12449410668499, 0.665608417475596, 0.963759744539857, 0.0094440828218279, 0.30210887780413],
    [0.318960401097649, 1.01282869212708, -0.767172456862888, 2.55143102370184, 0.245290916413069, 0.315865243552253, 0.893548306967032, 2.43927809024665],
    [-0.595660498691777, 1.58963820029007, 1.24498786024147, 1.87172505361727, 0.185263509862125, 0.757211570162326, 0.268902422041939, 1.13619751292737],
    [0.0049377768281426, 0.0049377768281426, -0.610967449682908, -0.610967449682908, 0.305103095248342, 0.305103095248342, 0.829782966482353, 0.829782966482353],
    [-1.19992581964387, -1.19992581964387, 3.80709493469529, 3.80709493469529, 0.240982897812501, 0.240982897812501, 0.819420722992855, 0.819420722992855]])
RSDA_CENTERS = np.array([
    [-1.23428827987628, 4.67301230796956, -3.0507712321393, 3.82452701556006, -2.82323017408352, 3.93719765840651, -3.25159849157662, 2.90205215754379],
    [-2.42558537827368, 0.748947243307221, 0.509169110726066, 3.19330207449047, -2.04691047174564, 0.708310451217423, -2.28942751414778, 0.855668011278008],
    [-2.53868887633764, -0.340830781345192, -1.29838760542865, 0.288969711475695, -0.362732778322803, 1.32973370034904, -0.999055235280804, 1.11963409444104],
    [-0.14262356215159, -0.14262356215159, -1.64821971809266, -1.64821971809266, -0.82630771612522, -0.82630771612522, 0.147293019784264, 0.147293019784264],
    [3.19082238527466, 3.19082238527466, -1.01102422070424, -1.01102422070424, -0.452724804946224, -0.452724804946224, -0.168541011560856, -0.168541011560856],
    [-1.70351313814321, 1.73586399333249, -0.808932581527714, 2.35291861222249, -1.40232173633719, 1.90588311220391, -0.755573180686632, 2.64322451652407],
    [-0.321786860028804, 1.02339426755449, 1.71659585620747, 2.89361781928518, -1.04352149502562, 0.204924786916273, -0.509164309299009, 0.802866579452308],
    [-1.69391695775389, 0.98879359922989, -2.28780431324404, 0.604076567745438, 0.0750320048158895, 2.95090311780234, -2.00697322803849, 0.726727705360033],
    [-2.32911245086596, 0.650787955652419, -1.32006511661178, 1.8482735822598, -1.71539464457649, 1.50088444916199, -1.88328669893577, 1.14533680061826],
    [-0.279843371301039, -0.279843371301039, 0.0683820171112301, 0.0683820171112301, 0.572850183316869, 0.572850183316869, 0.733741383186414, 0.733741383186414],
    [-1.38489377403274, -1.38489377403274, -1.64188282882492, -1.64188282882492, -0.903196652636478, -0.903196652636478, 0.0372910049639773, 0.0372910049639773]])
RSDA_TOPS = np.array([
    [-2.56177006868371, 1.51183083166151, -3.91558258475079, 1.31579145276595, -2.27383513056976, 3.09657540030282, -1.52957653188313, 2.001468817147],
    [-1.926920231831, 0.418908533985764, -0.0580089098113837, 2.1985798366718, -0.874462531559542, 0.712945522426028, -0.853462398279788, 1.67742294512446],
    [0.335571179097667, 2.04167514072466, -0.186411646188548, 1.08927794502429, -0.614261571055434, 0.0844043809056448, -1.19161710930489, 0.729725028562856],
    [1.28394278177729, 1.28394278177729, -0.896048326293145, -0.896048326293145, -1.28726638050606, -1.28726638050606, 0.702691892627083, 0.702691892627083],
    [-0.28012484085016, -0.28012484085016, -2.81304950663862, -2.81304950663862, -0.4290067118302, -0.4290067118302, 1.16306661514215, 1.16306661514215],
    [-1.55922463104169, 1.13735957536809, -1.42885596726987, 0.60742478077756, -1.22253138598715, 0.619814645298285, -1.97874923090827, 0.662497104998163],
    [-1.98191605398112, -0.90467733836695, -0.219322126934474, 0.485899473070056, -0.334015547870854, 0.287460870892178, -0.638784840095722, 0.425085239141672],
    [0.220370214304307, 2.12310156178917, -1.17371680823868, 0.933054766235291, -0.341006730419029, 1.74542587161817, -0.866266269255495, 0.83933166914582],
    [-0.735529735295317, 1.49048838664002, -0.63963359814541, 1.50314851298283, -1.33462244120014, 0.866613211195813, -0.763747974880578, 1.25260509118174],
    [0.407202856965896, 0.407202856965896, -0.36598501748742, -0.36598501748742, -0.211827600622776, -0.211827600622776, -0.591241842265973, -0.591241842265973],
    [1.71484028713582, 1.71484028713582, -0.0180781590896744, -0.0180781590896744, -1.41993581885713, -1.41993581885713, 0.59803100894606, 0.59803100894606]])


def rsda_intervals(a):
    return a.reshape(len(a), -1, 2)


def align_signs(ours, ref):
    """Principal axes have arbitrary signs: flip our component k if that matches the reference better."""
    out = ours.copy()
    for k in range(ours.shape[1]):
        flipped = -ours[:, k, ::-1]
        if np.abs(flipped - ref[:, k]).max() < np.abs(ours[:, k] - ref[:, k]).max():
            out[:, k] = flipped
    return out


@pytest.mark.parametrize("method,kw,ref", [("centers", {}, RSDA_CENTERS), ("vertices", {"vertex_weighting": "vertex"}, RSDA_TOPS)])
def test_matches_rsda(method, kw, ref):
    X = rsda_intervals(RSDA_DATA)
    assert (X[..., 0] == X[..., 1]).sum() == 16
    T = IntervalPCA(n_components=None, method=method, **kw).fit_transform(X)
    np.testing.assert_allclose(align_signs(T, rsda_intervals(ref)), rsda_intervals(ref), atol=1e-10)


def test_object_weighting_differs_only_with_degenerate_intervals():
    X = rsda_intervals(RSDA_DATA)
    a = IntervalPCA(None, method="vertices", vertex_weighting="vertex").fit(X)
    b = IntervalPCA(None, method="vertices", vertex_weighting="object").fit(X)
    assert not np.allclose(a.explained_variance_, b.explained_variance_)
    X2 = X.copy()
    X2[..., 1] += 0.1                                   # no degenerate interval left
    a = IntervalPCA(None, method="vertices", vertex_weighting="vertex").fit(X2)
    b = IntervalPCA(None, method="vertices", vertex_weighting="object").fit(X2)
    np.testing.assert_allclose(a.explained_variance_, b.explained_variance_)


@pytest.mark.parametrize("method,weighting", [("centers", "vertex"), ("vertices", "vertex"), ("vertices", "object")])
def test_closed_form_matches_vertex_enumeration(method, weighting):
    rng = np.random.RandomState(0)
    for _ in range(10):
        n, p = rng.randint(5, 15), rng.randint(2, 5)
        lo = rng.randn(n, p)
        X = np.stack([lo, lo + rng.rand(n, p) * (rng.rand(n, p) > 0.25)], axis=2)
        pca = IntervalPCA(None, method=method, vertex_weighting=weighting).fit(X)
        if method == "centers":
            P, W = X.mean(axis=2), np.ones(n)
        else:
            P, W = [], []
            for i in range(n):
                V = np.unique(np.array(list(itertools.product(*X[i]))), axis=0)
                P.append(V)
                W += [1.0] * len(V) if weighting == "vertex" else [1.0 / len(V)] * len(V)
            P, W = np.vstack(P), np.array(W)
        W = W / W.sum()
        mu = W @ P
        C = ((P - mu) * W[:, None]).T @ (P - mu)
        sd = np.sqrt(np.diag(C))
        np.testing.assert_allclose(pca.explained_variance_, np.sort(np.linalg.eigvalsh(C / np.outer(sd, sd)))[::-1], atol=1e-12)
        # every projected rectangle is exactly the range of the projected vertices
        T = pca.transform(X)
        for i in range(n):
            V = (np.array(list(itertools.product(*X[i]))) - pca.mean_) / pca.scale_ @ pca.components_.T
            np.testing.assert_allclose(T[i, :, 0], V.min(axis=0), atol=1e-12)
            np.testing.assert_allclose(T[i, :, 1], V.max(axis=0), atol=1e-12)


def test_attributes_and_centers():
    X = IntervalData.make_interval_blobs(n_samples=60, n_dims=4, random_state=0).get_intervals()
    pca = IntervalPCA(n_components=2).fit(X)
    assert pca.components_.shape == (2, 4) and pca.correlations_.shape == (4, 2)
    np.testing.assert_allclose(pca.components_ @ pca.components_.T, np.eye(2), atol=1e-12)
    assert 0 < pca.explained_variance_ratio_.sum() <= 1
    # centers method: projected midpoints lie inside their rectangles and correlations are Pearson's
    T, C = pca.transform(X), pca.transform_centers(X)
    assert np.all(T[..., 0] <= C + 1e-12) and np.all(C <= T[..., 1] + 1e-12)
    for j in range(4):
        assert pca.correlations_[j, 0] == pytest.approx(np.corrcoef(X[:, j].mean(axis=1), C[:, 0])[0, 1])
    unscaled = IntervalPCA(n_components=2, scale=False).fit(X)
    np.testing.assert_array_equal(unscaled.scale_, np.ones(4))


def test_pca_validation():
    X = IntervalData.make_interval_blobs(n_samples=20, n_dims=3, random_state=0).get_intervals()
    with pytest.raises(ValueError):
        IntervalPCA(method="tops")
    with pytest.raises(ValueError):
        IntervalPCA(vertex_weighting="sample")
    with pytest.raises(ValueError):
        IntervalPCA(n_components=5).fit(X)
    bad = X.copy(); bad[0, 0] = [2.0, 1.0]
    with pytest.raises(ValueError):
        IntervalPCA().fit(bad)
    bad = X.copy(); bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        IntervalPCA().fit(bad)
    const = X.copy(); const[:, 1] = [0.0, 1.0]
    with pytest.raises(ValueError):
        IntervalPCA().fit(const)
    with pytest.raises(RuntimeError):
        IntervalPCA().transform(X)
    with pytest.raises(ValueError):
        IntervalPCA().fit(X).transform(X[:, :2])


# ------------------------------------------------------------------ distance embeddings
X = IntervalData.make_interval_blobs(n_samples=120, n_clusters=3, n_dims=4, random_state=1).get_intervals()


def test_classical_mds_of_euclidean_distance_is_pca_of_bounds():
    from sklearn.decomposition import PCA
    coords, info = distance_embedding(X, metric="euclidean", method="classical", n_components=3)
    P = PCA(3).fit_transform(X.reshape(len(X), -1))
    for k in range(3):
        assert min(np.abs(coords[:, k] - P[:, k]).max(), np.abs(coords[:, k] + P[:, k]).max()) < 1e-9
    assert info["negative_share"] < 1e-10
    assert info["explained"] == pytest.approx(PCA(3).fit(X.reshape(len(X), -1)).explained_variance_ratio_.sum())


@pytest.mark.parametrize("metric", ["hausdorff", "jaccard", "hedjazi"])
def test_smacof_improves_on_classical_and_tsne_keeps_neighbors(metric):
    c, ci = distance_embedding(X, metric=metric, method="classical")
    s, si = distance_embedding(X, metric=metric, method="smacof", random_state=0)
    t, ti = distance_embedding(X, metric=metric, method="tsne", random_state=0)
    assert si["stress1"] <= ci["stress1"] + 1e-9
    assert "stress1" not in ti and "kl_divergence" in ti
    assert ti["trustworthiness"] >= ci["trustworthiness"] - 0.02
    assert c.shape == s.shape == t.shape == (len(X), 2)


def test_precomputed_distances_and_helpers():
    from interClusLib.metric import distance_matrix, DISTANCE_FUNCTIONS
    D = distance_matrix(DISTANCE_FUNCTIONS["hausdorff"], X)
    a, _ = distance_embedding(X, metric="hausdorff")
    b, _ = distance_embedding(distances=D)
    np.testing.assert_allclose(a, b, atol=1e-10)
    coords, values = classical_mds(D, 2)
    assert np.all(np.diff(values) <= 1e-9)
    assert stress1(D, coords) == pytest.approx(distance_embedding(distances=D)[1]["stress1"])
    with pytest.raises(ValueError):
        distance_embedding(X, method="umap")
    with pytest.raises(ValueError):
        distance_embedding()
    with pytest.raises(ValueError):
        distance_embedding(distances=np.ones((3, 4)))
    with pytest.raises(ValueError):
        distance_embedding(X, n_components=len(X))
