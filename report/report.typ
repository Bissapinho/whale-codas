#let n = json("numbers.json")
#let m = n.methods
// Keep ranges such as 11–12 on one line.
#show regex("\\d+–\\d+"): it => box(it)
#show regex("\\d+(\\.\\d+)? \\(\\d+–\\d+\\)"): it => box(it)
#let red-ink = rgb("#c00000")
#set document(title: "How many coda types do sperm whales have?")
#set page(paper: "a4", margin: (x: 2.1cm, y: 1.9cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.4pt, lang: "en", region: "gb")
#set par(justify: true, leading: 0.58em, spacing: 0.85em)
#set heading(numbering: "1.")
#show heading: it => block(above: 1.1em, below: 0.6em, text(size: 11.5pt, it))
#show figure.caption: it => align(left, text(size: 8.8pt, it))
#show link: set text(fill: rgb("#1757ac"))
#set figure(gap: 0.6em, placement: auto)
#set table(stroke: none, inset: (x: 5pt, y: 3.2pt))

#align(center)[
  #text(size: 15.5pt, weight: "bold")[How many coda types do sperm whales have? \ A count that depends on the method]
  #v(0.1em)
  #text[Alexandre Galle] · Advanced Machine Learning, DSBA, CentraleSupélec \
  Code: #link("https://github.com/Bissapinho/whale-codas")
]

#block(stroke: 0.8pt + red-ink, inset: 7pt, width: 100%, text(fill: red-ink, size: 9pt)[
  *Use of AI.* An AI assistant (Claude, Anthropic) was used for some tasks.
  *(1) Research, maths, code:* it read the source I provided to assess my question and propose some tweaks. It also helped to write the code, notably the scripts (data preparation, comparison of methods, etc.) and the tests. The models were mostly written by me.
  *(2) Analysis of results:* It read my interpretation and proposed some fixes (removing coda duplicates for instance).
  *(3) Rephrasing:* it rephrased a few sentences, mainly in the parts about the literature.
])

= The question, and where the labels come from

Sperm whales communicate with _codas_: short series of clicks, told apart by the time between clicks. Studies describe their repertoire as a list of coda types, 21 in the Caribbean, and build on that number. Sharma et al. @sharma recently recombined these types into 18 rhythms and 5 tempos, and used the counts to estimate how much information a coda can carry. But nobody observes a "type": it is a group found by an algorithm. I therefore ask: *does the number of coda types come from the whales, or from the algorithm?*

The published labels do not seem to be a general truth. Gero et al. @gero defined these types with OPTICS @optics, a density clustering method, on 4,116 codas, and set its threshold by eye on a plot of the data, so we cannot be certain that these clusters are the real coda types. Agreement with these labels thus means agreement with another algorithm, not accuracy. I call them _published labels_ and use them only afterwards, for comparison.

I started with three hypotheses. *H1:* a Gaussian mixture selected by BIC finds too many types, because real types are not Gaussian and one type is cut into several components. *H2:* this gets worse with more data. *H3:* HDBSCAN is closer to the published labels because it assumes no cluster shape. H3 has a rival explanation: HDBSCAN and OPTICS are relatives, so they may agree for that reason alone.

= Data

The file published with @sharma contains #n.n_codas codas recorded off Dominica between #n.first_year and #n.last_year. I keep codas of 5 clicks, the most common length, so that each coda is four positive inter-click intervals (ICIs) and no padding zero enters a model.

#figure(
  table(columns: 7, align: (left, right, right, right, right, right, right),
    table.hline(stroke: 0.8pt),
    [Published type], [1+1+3], [5R1], [5R3], [5R2], [2+3], [noise],
    table.hline(stroke: 0.4pt),
    [Codas], ..("1+1+3", "5R1", "5R3", "5R2", "2+3").map(t => n.types.at(t).n), n.n5_noise,
    [Mean duration (s)], ..("1+1+3", "5R1", "5R3", "5R2", "2+3").map(t => n.types.at(t).duration), [–],
    table.hline(stroke: 0.8pt)),
  caption: [The #n.n5 five-click codas studied. The three "5R" types have similar, nearly regular rhythms and differ mainly by their duration.]) <tab-data>

Checking the file changed the sample. *Some codas are recorded twice:* #n.n5_twins_removed five-click codas have a twin of the same day whose four intervals all agree within half a millisecond, while almost no such pair exists across different days. In #n.n5_twin_groups_two_units cases the two copies are even assigned to different social units. I keep one copy. *Codas are not independent:* the five busiest days hold #n.top5_share% of the sample. *Clan and type are confounded:* nearly all 5R3 codas come from the second clan, EC2, recorded on only #n.n5_days_ec2 days. The paper describes the whole file as EC1, but #n.n_ec2 of its codas are labelled EC2.

I compare three representations: raw ICIs, log ICIs (the main one: slowing a whole coda down only shifts it), and ICIs divided by the duration, which keep the rhythm and drop the tempo.

= Methods

*Gaussian mixtures* (session 6) with full covariances, fitted by EM. The number of components K minimises one of three criteria (session 8):
$ "AIC" = -2 ell + 2 p, quad "BIC" = -2 ell + p log n, quad "ICL" = "BIC" - 2 sum_(i,k) gamma_(i k) log gamma_(i k), $
where $ell$ is the log-likelihood, $p$ the number of free parameters (15 per component in dimension 4, minus 1) and $gamma_(i k)$ the probability that coda $i$ belongs to component $k$. BIC @schwarz asks which mixture describes the density best. ICL @icl adds the entropy of the assignments, so it also punishes components that overlap: it looks for clusters rather than Gaussian pieces. *HDBSCAN* @hdbscan (session 4) needs no K, but a smallest group size. I vary it, and use 1% of the sample as the default. It may leave codas out as noise. *Ward* clustering (session 4) is cut where the average silhouette is highest.

*A failed attempt that mattered.* I first started EM from 10 k-means solutions, the usual kind of start. On simulated data with five truly Gaussian types (n = 3,000), BIC then gave a wrong count in #n.kmeans_wrong samples, usually 6 or 7. The k-means starts tended to merge the rarest type (1% of codas) with a large one, and BIC added a component to repair the fit. This would have looked like evidence for H1. I now use 40 short runs from k-means++ seeds, and finish the best four @emstart. On the same samples this gives 5 in #n.new_right. All results below use this version.

= Results

== On the same codas, the answers go from 2 to more than 20

#figure(image("../figures/fig1_map.pdf", width: 100%),
  caption: [Three answers for the same codas (log ICIs, first two principal components). Orange crosses: codas left out as noise. Ellipses: components at two standard deviations. HDBSCAN uses the 1% rule here, which is just too strict for the 73 codas of type 2+3.]) <fig-map>

#let row(name, key) = (name, ..("raw", "log", "norm").map(r => (m.at(r).at(key).at("range", default: str(m.at(r).at(key).k)), m.at(r).at(key).ari)).flatten())
#figure(
  table(columns: 7, align: (left, center, center, center, center, center, center),
    table.hline(stroke: 0.8pt),
    [], table.cell(colspan: 2)[Raw ICIs], table.cell(colspan: 2)[Log ICIs], table.cell(colspan: 2)[Rhythm only],
    [Method], [K], [ARI], [K], [ARI], [K], [ARI],
    table.hline(stroke: 0.4pt),
    ..row([Mixture, AIC], "aic"), ..row([Mixture, BIC], "bic"), ..row([Mixture, ICL], "icl"),
    [HDBSCAN, size 15 to 200], ..("raw", "log", "norm").map(r => (m.at(r).hdbscan_k, m.at(r).hdbscan_ari)).flatten(),
    ..row([Ward, best silhouette], "ward"),
    table.hline(stroke: 0.8pt)),
  caption: [Number of groups K and agreement (ARI) with the published labels, noise counted as a group. For mixtures, K is the range over five seeds (AIC is limited by the largest K tried, 25) and ARI is that of the best fit. For HDBSCAN, both are ranges over the smallest group size.]) <tab-methods>

@tab-methods shows that no count is neutral. On log ICIs, BIC selects 11 or 12 components depending on the seed (11 for the best fit), ICL selects #m.log.icl.range, HDBSCAN 3 to 5 and Ward #m.log.ward.k. Dropping the tempo leaves HDBSCAN with only #m.norm.hdbscan_k groups, and up to half of the codas as noise. Types 5R2 and 5R3 have almost the same rhythm, and 5R1 a close one, so *whether they are one type or several is partly decided by the representation, before any algorithm runs.*

The BIC components are not random. Of the 11, #n.components.at("1+1+3") cover the published type 1+1+3, #n.components.at("5R1") cover 5R1 and #n.components.at("5R3") cover 5R3. Types 5R2 and 2+3 have one each, and the last is a wide component that collects the noise. BIC therefore does cut published types into pieces. When a mixture is refitted inside one type, its pieces follow social units a little more than chance (for 5R1, adjusted mutual information #n.split.at("5R1").ami against #n.split.at("5R1").null when units are shuffled between days), but this is too weak to call them dialects.

#figure(image("../figures/fig2_selection.pdf", width: 100%),
  caption: [Choosing K for a mixture on log ICIs. A: BIC is almost flat from 11 to 14. B: five repeats of 5-fold cross-validation (thin lines) and their mean, holding out random codas or whole recording days.]) <fig-selection>

Is BIC over-fitting, then? Not in the sense of prediction. When whole days are held out (@fig-selection B), the likelihood of unseen codas rises steeply up to about 8 components, more slowly to 11, and is then flat (the best K is #n.cv.day.low to #n.cv.day.high depending on the split). The extra components describe something real in the density: sub-groups, or simply a shape that is not Gaussian. The mistake would be to call each of them a coda type without asking which.

== With a known answer, shape alone misleads BIC

On real codas nobody knows the true K, so I simulate codas from five types. They have the positions, spreads and frequencies of the published types, and only the *shape* of the noise changes: Gaussian, flat, skewed or heavy-tailed. The flat shape was added after seeing that 1+1+3 is flatter than a Gaussian (excess kurtosis #n.split.at("1+1+3").kurt).

#figure(image("../figures/fig3_simulation.pdf", width: 100%),
  caption: [Groups found as the sample grows. Four left panels: simulated codas with five true types (median and 10 to 90% range over 20 samples). Right: random subsets of the real codas, where the truth is unknown.]) <fig-sim>

With Gaussian types BIC is right in all 20 samples of each size from n = 1,000. With the same centres and covariances but another shape, it finds #n.sim.flat_6000_BIC types at n = 6,000 for flat types, #n.sim.skewed_6000_BIC for skewed ones and #n.sim.heavy_6000_BIC for heavy tails. *This supports H1 and H2:* the wrong shape is enough to inflate K, and more data make it worse. This is logical. BIC looks for the best Gaussian approximation of the density, and with more data it can afford a finer one. The median count stays at 4 or 5 for HDBSCAN (1% rule) and between 4 and 6 for ICL, whatever the shape.

The real codas behave like the non-Gaussian panels: BIC goes from #n.stab.at("size|300|BIC") types with 300 codas to #n.stab.at("full|all|BIC") with all of them (median and range over seeds).

== But the opposite story fits just as well

It is tempting to conclude that there are about five types and that BIC is wrong. One more simulation forbids it. I compare two worlds of the size of the real sample. In world A there are 5 flat types, plus the real noise codas. In world B there are 11 overlapping Gaussian types, namely the mixture that BIC selected.

#let rv(w, k) = n.rival.at(w + "|" + k)
#figure(
  table(columns: 5, align: (left, center, center, center, center),
    table.hline(stroke: 0.8pt),
    [], [BIC], [ICL], [HDBSCAN, 1%], [HDBSCAN, size 15],
    table.hline(stroke: 0.4pt),
    [World A: 5 flat types and noise], ..("BIC", "ICL", "HDBSCAN 1%", "HDBSCAN 15").map(k => rv("A", k).k),
    [World B: 11 Gaussian types], ..("BIC", "ICL", "HDBSCAN 1%", "HDBSCAN 15").map(k => rv("B", k).k),
    [Real codas], ..("BIC", "ICL", "HDBSCAN 1%", "HDBSCAN 15").map(k => n.stab.at("full|all|" + k)),
    table.hline(stroke: 0.8pt)),
  caption: [Groups found in two simulated worlds (median, 10 to 90% range over 20 samples) and on the real codas (over five seeds).]) <tab-rival>

World B reproduces the real counts, HDBSCAN included (@tab-rival). It was fitted to the real codas, so a good match is expected and does not prove it. But it shows that *HDBSCAN would answer 4 or 5 even if there were 11 types*, because it counts groups separated by a gap, not types. The two methods answer different questions, and the data do not say which question is the right one for whales.

== What survives, and what follows the setting

Across half of the recording days, HDBSCAN (1% rule) finds #n.stab.at("days|0.5|HDBSCAN 1%") groups and BIC #n.stab.at("days|0.5|BIC"). Holding whole days out or the same number of random codas makes no clear difference. Removing any one social unit leaves HDBSCAN at #n.units.at("HDBSCAN 1%") groups, but BIC then ranges over #n.units.BIC (one fit per unit, so only the range is meaningful). A stable count can hide a change of content. With groups of at least 15 codas, HDBSCAN finds all five published types on the full sample, but only four on clan EC1, where 5R3 is almost absent. Part of the "repertoire" is thus a mix of two clans.

#figure(image("../figures/fig4_settings.pdf", width: 100%),
  caption: [The count against the setting. A: HDBSCAN on the five-click codas. B: number of modes in the density of coda durations (clan EC1, all lengths), with the 10 to 90% range when recording days are resampled.]) <fig-settings>

Between sizes 15 and 400, the setting still decides between 3 and 5 groups; at 10 it gives 6 or 7 (@fig-settings A). The rare 2+3 is lost when a group needs 60 codas. When it needs 200, 5R2 is absorbed by 1+1+3 on log ICIs, but by 5R1 on raw ones. The five tempos of @sharma have the same weakness. I reproduce them exactly with the bandwidth of 0.035 s used in the authors' code. They do not depend on any one unit, and survive in #n.tempo.day5% of the day resamples. But the count goes from #n.tempo.max to #n.tempo.min as the bandwidth grows, and two standard rules (#n.tempo.silverman and #n.tempo.scott s) give #n.tempo.silverman_k. *Stability to the data is not stability to the setting.* Resampling the codas only checks the first.

= Discussion

*What seems to come from the whales.* Three dense groups, 1+1+3, 5R1 and 5R3, are found by HDBSCAN at every group size from 15 to 200, on raw and on log ICIs. 5R2 and 2+3 are also separate groups, but smaller, so they depend on the size one accepts. Inside the large groups the density is more complex than one Gaussian, and this carries over to unseen days.

*What comes from the method.* The total does. It depends on the representation (is tempo part of the type?), on what a type is (a Gaussian piece or a separated group?), on one setting, and for BIC on the sample size.

*On the hypotheses.* H1 and H2 hold in simulation: shape alone can produce the excess, and it grows with n. For real codas they are plausible, not proven, as world B shows. H3 is only half answered. In simulation HDBSCAN does resist changes of shape. But its high agreement with the published labels (ARI #m.log.hdbscan_ari on log ICIs) cannot be read as accuracy, because the labels come from a method of the same family.

*Limits.* The simulated types take their centres from the published labels, so they are well separated by construction, which favours HDBSCAN. All types in a simulated sample have the same shape, unlike the real ones. I studied only 5-click codas. I also tried to rebuild the published labels with the OPTICS of scikit-learn, and failed: at the published threshold it leaves #n.optics_noise% of codas as noise, against 6% in @gero, where the software and the sample differ. Other settings, which I could only pick by looking at the labels, reach an ARI of #n.optics_best_ari. The method can thus give these labels, but its setting decides, which also supports the rival explanation of H3. Finally, I had seen a pilot analysis before fixing the settings, so they were not chosen fully blind.

= Conclusion

Asking how many coda types there are has no answer until one says what a type is. For 5-click codas described by their log intervals, I find 3 to 5 if a type is a separated group of at least 15 codas. I find 11 or 12 if it is a component of the best Gaussian mixture, and in simulation this number grows with the sample. A count should therefore be published with its representation, its setting, and the range obtained when the setting moves. Choosing between the two definitions needs evidence from outside the intervals, for example whether whales answer differently to two variants of the same type.

#set text(size: 8.8pt)
#set par(leading: 0.5em, spacing: 0.6em)
#bibliography("references.bib", title: "References", style: "ieee")
#text(size: 8.8pt)[Recordings and annotations: The Dominica Sperm Whale Project, distributed with @sharma.]
