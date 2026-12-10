---
title: "24 - Staff and Principal Leadership"
tags: [interviews, leadership, staff, principal, strategy, behavioral, technical-strategy]
---

# 24. Staff and principal leadership

[Contents](../README.md) | [Previous: ML system design cases](./23_ml_system_design_cases.md) | [Next: Graph learning and knowledge graphs](./25_graph_learning_and_knowledge_graphs.md)

> *Seniority is measured by the size of the mistakes you prevent, not the size of the systems you build.*

## Why this matters at Staff and Principal level

By the time a candidate reaches a Staff or Principal loop, every interviewer has already assumed they can train a two-tower model, debug a calibration drift and sketch a serving stack. The leadership round is where loops are actually decided, and it is the round most often run badly. Interviewers ask "tell me about a conflict", accept a well-rehearsed STAR story, and write "strong communicator" in the packet. That tells the hiring committee nothing. The purpose of this round is to reconstruct, from evidence, how a person *makes decisions when nobody hands them the problem*: what they choose to work on, what they refuse, how they move peers and executives who do not report to them, and how they behave when they are wrong.

In search, recommendation and ads, leadership failures are unusually expensive because the systems are coupled and the metrics are slippery. A Staff engineer who ships a retrieval change that lifts offline recall and quietly cannibalises ads revenue has made a leadership error, not a modelling error: they did not own the cross-system consequence. A Principal who lets three teams each build a vector store has wasted years of headcount. The thing nobody tells you is that most senior ML careers plateau not on technical depth but on *scope selection* — picking problems that are tractable and visible rather than problems that are important and ambiguous.

The two levels differ in kind, not just degree. Staff engineers multiply a team or a few teams: they set technical direction for a product area, unblock hard problems, and raise the bar of the people around them. Principal engineers shape an organisation's multi-year technical bets: whether to invest in generative retrieval, whether to consolidate ranking stacks, whether to build or buy the LLM layer. Their output is mostly decisions and the conditions under which those decisions get revisited. The interviewer's job is to find out which of these the candidate has actually done, as opposed to observed.

This chapter gives interviewers a probing method that defeats rehearsed narratives, and gives candidates a model of what strong evidence looks like. Every question here has a model answer that describes the *anatomy* of a strong story and then gives an example narrative from the search/reco/ads domain. Candidates should not memorise the narratives; they should check their own stories against the anatomy.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Scope | A component or model; well-defined quarter-scale goals | A product area or platform across 2-5 teams; half-to-multi-year | An org or company-wide technical direction; multi-year, multi-org |
| Ambiguity | Executes a problem once framed | Frames the problem; decides what not to do | Identifies which problems the org should exist to solve; reframes strategy |
| Leverage | Own output, plus helping teammates | Multiplies teams through designs, standards, reviews, mentoring | Multiplies the org through strategy, platforms, talent bar and culture |
| Technical strategy | Contributes to designs | Authors area roadmaps, makes build-vs-buy calls with TCO | Makes and sequences irreversible bets with explicit kill criteria |
| Influence | Within team, through code and reviews | Across peer teams and with directors, without authority | With VPs/execs and external partners; changes what leadership believes |
| Failure handling | Fixes bugs, writes postmortems | Leads incidents, fixes systemic causes across teams | Changes processes and incentives that produced the failure class |

## Primer: what you must own

This primer covers what interviewers mean by Staff and Principal leadership in search, recommendation and ads organisations, and how to show it, or probe for it, convincingly. It is about judgement rather than maths, so most sections use worked scenarios instead of numeric examples, and diagrams for the decision processes. The order runs from who you are (archetypes and leverage), to how your stories are tested (probing), to the artefacts you produce (strategy, roadmaps, build-versus-buy, research funnels, bets), and finally to how you lead people and risk (executives, disagreement, incidents, bar-raising and responsible AI). Each section starts with the idea in one sentence, then builds intuition, then gives any formula with every symbol defined.

### 1. Staff and principal archetypes

**The idea in one sentence.** Staff+ work comes in four recurring shapes, and a strong candidate knows which shape they are rather than pretending to be all four.

**Building intuition.** Think of a hospital. One senior doctor runs a ward for years and is judged by how that ward improves. Another designs how all wards share records and equipment. A third is called in for the case nobody else can crack. A fourth works beside the hospital director, carrying the director's priorities into rooms the director cannot attend. All four are senior, but they are judged by different results. Most companies recognise the same four shapes of Staff+ work:

- **Tech lead.** Owns direction and execution for one area (e.g., ads ranking). Measured by the area's trajectory over years.
- **Architect.** Owns coherence across a domain (e.g., the retrieval stack used by search, feed and ads). Measured by the quality of interfaces and the absence of duplicated systems.
- **Solver.** Parachutes into the hardest problem of the moment (e.g., a 9% online-offline gap in the CVR model; see [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md)). Measured by intractable problems made tractable.
- **Right hand.** Extends an executive's bandwidth across the org. Measured by organisational outcomes the exec could not drive alone.

The table below puts the four side by side.

| Archetype | Scope | Typical example | Measured by |
| --- | --- | --- | --- |
| Tech lead | One area, deep | Ads ranking | The area's trajectory over years |
| Architect | One domain, wide | Retrieval stack shared by search, feed and ads | Interface quality, no duplicated systems |
| Solver | The current hardest problem | A 9% online-offline gap in the CVR model | Intractable problems made tractable |
| Right hand | An executive's whole org | Driving a cross-org priority | Outcomes the exec could not drive alone |

**A worked scenario.** A candidate says: "I led the ranking roadmap, redesigned the shared embedding service, fixed the CVR gap and ran the org's planning process." That sounds impressive but raises a flag: four archetypes in one story usually means shallow ownership of each. A stronger answer is: "I am primarily an architect. My main result is that three teams now use one embedding service instead of building their own. I also acted as a solver once, on the CVR gap, and here is what I did." The interviewer now knows how to judge the candidate and which evidence to ask for.

**What makes Principal different.** Principal is not "Staff with more years". The distinguishing properties are:

- the **time horizon** of the decisions (years, not quarters);
- their **reversibility** (often one-way doors, meaning decisions that are expensive or impossible to undo; see Section 8);
- the **number of organisations** whose plans change because of them;
- whether the person **sets the agenda** rather than responds to it.

The diagram below shows these four dimensions moving from a Staff profile to a Principal profile.

```mermaid
flowchart LR
    subgraph Staff
        S1[Horizon: quarters]
        S2[Mostly two-way doors]
        S3[Changes plans of own team or area]
        S4[Executes a given agenda well]
    end
    subgraph Principal
        P1[Horizon: years]
        P2[Often one-way doors]
        P3[Changes plans of several orgs]
        P4[Sets the agenda]
    end
    S1 --> P1
    S2 --> P2
    S3 --> P3
    S4 --> P4
```

**A common confusion.** Seniority is often mistaken for scope of code or size of team managed. Neither is the test. A Principal who wrote little code but changed the multi-year direction of three organisations is operating at Principal level; a Staff engineer who shipped a large system inside an agenda someone else set is not, however excellent the system.

### 2. The anatomy of leverage

**The idea in one sentence.** Leverage is impact per unit of the candidate's own time, and it comes from two sources: making other teams faster, and making decisions better than what would have happened anyway.

**Building intuition.** Picture two engineers with the same calendar. The first spends a year building a great model for one team. The second spends the same year building a shared feature pipeline that lets four teams launch experiments twice as fast, and also talks the org out of a costly project. The second engineer may have written less code, but their impact is spread across many teams and one large decision. That multiplication, per hour of their own time, is leverage.

**The formula.** A useful decomposition for an interviewer is:

$$
\text{Impact} = \sum_{\text{teams } t} \left( \Delta \text{velocity}_t \times \text{value per unit velocity}_t \right) + \sum_{\text{decisions } d} \left( \text{EV}(d) - \text{EV}(\text{default}_d) \right)
$$

Here $t$ ranges over the teams the person affected, $\Delta \text{velocity}_t$ is how much faster team $t$ now delivers (for example, extra launches per year), and $\text{value per unit velocity}_t$ is what each unit of that speed is worth to the business. The second sum ranges over decisions $d$ the person drove; $\text{EV}(d)$ is the expected value of the decision that was actually taken, and $\text{EV}(\text{default}_d)$ is the expected value of what the organisation would have done without them.

The first term captures **multiplication** (platforms, standards, mentoring); the second captures **judgement** (decisions that differ from what would have happened anyway).

**A small worked example.** The numbers below are illustrative, to show how the terms combine.

- *Multiplication.* A shared experimentation tool lets three teams each ship one extra successful launch per year. Those launches are worth USD 1M, USD 2M and USD 0.5M respectively. The first term is $1 \times 1 + 1 \times 2 + 1 \times 0.5 = 3.5$ million dollars per year.
- *Judgement.* The org planned to build a fourth feature store: 6 engineers for a year at USD 0.4M each, so USD 2.4M, for roughly USD 0.4M of value, giving a default EV of $-2.0$ million. The candidate argued for extending an existing store instead, at an integration cost of USD 0.2M and the same value, so the chosen EV is $0.4 - 0.2 = +0.2$ million. The decision term is $0.2 - (-2.0) = 2.2$ million dollars.
- *Total.* About USD 5.7M, much of it from a decision that involved no code at all.

**The counterfactual is everything.** The phrase "what would have happened anyway" is the single most important counterfactual in the round. A candidate who led a migration that was already funded, scoped and staffed contributed execution, not leverage: the default would have produced roughly the same outcome, so $\text{EV}(d) - \text{EV}(\text{default}_d)$ is small. A candidate who argued the org out of building a fourth feature store contributed a decision with large counterfactual value and possibly no code at all.

The diagram shows how an interviewer separates the two sources of leverage from plain execution.

```mermaid
flowchart TD
    A[Candidate's own time] --> B[Multiplication]
    A --> C[Judgement]
    A --> D[Execution only]
    B --> B1[Platforms, standards, mentoring]
    B1 --> B2[Other teams move faster]
    C --> C1[Decision differs from the default]
    C1 --> C2[Counterfactual value]
    D --> D1[Work that would have happened anyway]
    D1 --> D2[Little leverage]
```

**A common confusion.** Large scope is not the same as large leverage. Leading a big, already-approved migration has large scope but may have a small counterfactual; one memo that stops a bad project has small scope but large counterfactual value.

### 3. Probing beyond STAR

**The idea in one sentence.** STAR helps candidates tell a story, but evaluating that story requires probes that force the conversation onto the decisions the candidate personally made.

**Building intuition.** STAR (Situation, Task, Action, Result) is a format for *telling* stories; it is not a method for *evaluating* them. It is like a well-formatted résumé: the structure is perfect, but the structure tells you nothing about whether the content is true or impressive. Rehearsed candidates fill STAR perfectly and reveal nothing. The fix is a **probing ladder**: a sequence of questions that moves from context to the decision, then tests the decision from several sides.

The ladder below is the order an interviewer climbs.

```mermaid
flowchart LR
    A[Context and stakes] --> B[Decision point]
    B --> C[Alternatives considered]
    C --> D[Evidence and reasoning]
    D --> E[Who disagreed and how]
    E --> F[Outcome with numbers]
    F --> G[Counterfactual]
    G --> H[What I would do differently]
```

**Concrete probes, in escalating order.**

1. **Decision isolation.** "What was the single decision in this story that you personally made, which someone else in your seat might have made differently?"
2. **Alternatives.** "What were the two strongest alternatives? Why did you reject each?" Weak candidates have one alternative, a straw man (an option set up only to be knocked down).
3. **Evidence.** "What data did you have at the time, not in hindsight?" Listen for the candidate separating what they knew from what they learned later.
4. **Opposition.** "Who was the most credible person who disagreed? What was their best argument?" If nobody disagreed, the decision was probably not consequential.
5. **Counterfactual.** "If you had not been there, what would have happened?" This separates contribution from proximity (being near a success is not the same as causing it; see Section 2).
6. **Reversal.** "Knowing what you know now, what would you change?" Strong candidates name a specific, non-flattering change. "I would have communicated more" is a non-answer.
7. **Second-order.** "What did this decision make harder later?" Every real decision has a cost.

**A worked scenario.** A candidate says: "We moved ads retrieval from a tree-based index to a two-tower model and revenue went up 3%."

| Probe | Weak answer | Strong answer |
| --- | --- | --- |
| Decision isolation | "We decided to go two-tower." | "I chose to keep the old index as a parallel candidate source for a quarter instead of replacing it outright." |
| Alternatives | "The alternative was doing nothing." | "Tuning the tree index, or adding a learned reranker on top. The reranker was cheaper but could not fix recall." |
| Evidence | "It obviously worked." | "At the time we only had offline recall@100 up 8% and no latency numbers at full QPS." |
| Opposition | "Everyone agreed." | "The infra lead argued that index refresh would be too slow for new campaigns. She was partly right." |
| Counterfactual | "It would have been worse." | "The team would have shipped the reranker; my estimate is about a third of the gain." |
| Reversal | "I would communicate more." | "I would have measured new-campaign cold start before launch; we discovered the refresh issue in production." |
| Second-order | "None." | "Two indexes doubled on-call for six months." |

The strong column shows a real decision, real alternatives, evidence separated from hindsight, a credible opponent, and costs.

**A common confusion: pronouns.** Pronoun tracking ("I" versus "we") matters but is overrated as a signal; some excellent leaders say "we" reflexively. Ask "what was your specific contribution" directly rather than counting pronouns.

### 4. Technical strategy documents

**The idea in one sentence.** A technical strategy is a diagnosis, a guiding policy and coherent actions, and for ML platforms it also needs sequenced bets, explicit non-goals and a metrics hierarchy.

**Building intuition.** A strategy works like a doctor's plan. First the diagnosis ("what is actually wrong, with numbers"), then a guiding policy ("the approach we will take, which rules out other approaches"), then coherent actions that follow from the policy. A list of projects without a diagnosis is not a strategy; it is a wish list. The test of a good guiding policy is that two engineers who never met the author can use it to settle an argument in the same way.

The diagram shows how the parts depend on each other.

```mermaid
flowchart TD
    A[Diagnosis with numbers] --> B[Guiding policy]
    B --> C[Sequenced bets]
    B --> D[Explicit non-goals]
    C --> E[Entry and kill criteria]
    C --> F[Metrics hierarchy]
    F --> F1[North-star]
    F --> F2[Guardrails]
    F --> F3[Diagnostics]
```

**What each part contains for an ML platform.**

- **Diagnosis with numbers.** "Our three ranking stacks cost 40% of ML infra spend; feature parity bugs caused 6 of last year's 11 SEV-2s; median time from idea to online A/B is 7 weeks." (A SEV-2 is a high-severity incident, one level below the most severe.)
- **Guiding policy.** A small number of principles that resolve future arguments without the author present, e.g., "one embedding service, many models"; "features are defined once, materialised many times"; "we buy commodity, we build where our data is the moat".
- **Sequenced bets** with entry criteria, kill criteria and expected value. Not a Gantt chart. Entry criteria say what must be true before a bet starts; kill criteria say what result would stop it (see Sections 7 and 8).
- **Explicit non-goals.** The most-read section by peer teams, because it tells them what you will *not* build, and therefore what they may still own.
- **Metrics hierarchy.** North-star (e.g., long-term retained engagement, advertiser value), guardrails (latency p99, revenue, ad load, complaint rate), and diagnostic metrics (recall@k, NDCG, calibration). [Chapter 36](./36_ml_product_sense_and_metric_trees.md) covers metric trees in depth.

**A worked scenario: reading the diagnosis.** Take the numbers above. Six of eleven SEV-2s, about 55%, came from feature parity bugs, meaning the same feature computed differently in training and serving. Three ranking stacks consume 40% of infra spend. Together these point to one root cause: duplicated feature and ranking logic. The guiding policy "features are defined once, materialised many times" follows directly, and so does a non-goal such as "we will not build a fourth ranking stack for the new surface". A 7-week idea-to-A/B time suggests a second bet on experimentation tooling. Notice that each action traces back to a number in the diagnosis.

**The three metric tiers compared.**

| Tier | Purpose | Examples | Who watches it |
| --- | --- | --- | --- |
| North-star | Defines success | Long-term retained engagement, advertiser value | Leadership, every team |
| Guardrails | Must not get worse | Latency p99, revenue, ad load, complaint rate | Launch reviews |
| Diagnostics | Explain why things moved | Recall@k, NDCG, calibration | Modelling teams |

**A common confusion.** Optimising a diagnostic metric is not progress on its own. An NDCG gain that does not move the north-star, or that breaks a guardrail, is a reason to investigate, not to launch.

### 5. A multi-year roadmap for search, recommendation and ads

**The idea in one sentence.** A credible three-year roadmap for a discovery platform sequences foundations before ambitions, because ambitious modelling bets are unmeasurable without trustworthy infrastructure.

**Building intuition.** You would not build the upper floors of a house before pouring the foundation, even if the upper floors are what buyers want. In ML, the "foundation" is the ability to trust your data and your measurements. If training features do not match serving features, or your A/B tests are too noisy to detect a 0.5% gain, then a clever generative retrieval model cannot be evaluated: you will not know whether it helped. So year 1 builds the means of measurement, year 2 consolidates duplicated systems on top of it, and year 3 places the ambitious bets.

The diagram shows a typical sequence.

```mermaid
flowchart TD
    Y1[Year 1 foundations] --> Y2[Year 2 consolidation]
    Y2 --> Y3[Year 3 bets]
    Y1 --> F1[Point-in-time feature store and logging]
    Y1 --> F2[Experimentation platform with CUPED and interleaving]
    Y1 --> F3[Shared embedding service and ANN index]
    Y2 --> C1[Unified multi-stage ranking framework]
    Y2 --> C2[Shared user embeddings across surfaces]
    Y2 --> C3[Calibration and auction-ready scores]
    Y3 --> B1[Generative retrieval pilots]
    Y3 --> B2[LLM-based relevance labelling at scale]
    Y3 --> B3[Long-term value optimisation]
```

**What the jargon means.**

- **Point-in-time feature store.** Stores feature values as they were at each past moment, so training data never "sees the future" (no label leakage).
- **CUPED and interleaving.** CUPED reduces A/B test variance by adjusting for each user's pre-experiment behaviour; interleaving mixes two rankers' results in one list to compare them with far less traffic. See [Chapter 1](./01_probability_statistics_and_experimentation.md).
- **Shared embedding service and ANN index.** One service that produces vectors and serves approximate nearest-neighbour search for every surface. See [Chapter 7](./07_ann_search_and_vector_indexing.md).
- **Calibration and auction-ready scores.** Predicted probabilities that match observed rates, which ad auctions need because they multiply probabilities by bids. See [Chapter 15](./15_computational_advertising.md).
- **Generative retrieval.** Models that generate item identifiers directly instead of searching an index. See [Chapter 9](./09_generative_retrieval.md).

**Production note: intermediate deliverables.** The roadmap's credibility comes from the *intermediate deliverables*. Every half should ship something that pays for itself (e.g., the shared ANN service reduces two teams' on-call burden in Q2) so the programme survives a reorg or a budget cut. Roadmaps that only pay out in year 3 are cancelled in year 2.

**A worked scenario.** Two roadmaps compete for funding. Roadmap A promises a 5% engagement gain in year 3 from a new unified model and nothing before. Roadmap B promises: in Q2, on-call reduction for two teams from the shared ANN service; in Q4, A/B tests that need 30% less traffic thanks to CUPED; in year 2, retirement of two of three ranking stacks; in year 3, the same modelling bet. In the middle of year 2 the company cuts budgets. Roadmap A has shown nothing and is cancelled. Roadmap B has already returned value every half and is protected, because cancelling it would undo visible savings.

**Trade-offs.** Front-loading foundations delays visible modelling wins, which can frustrate leadership. The cure is not to skip foundations but to choose foundation projects that each have a direct payoff someone will notice.

### 6. Build vs buy

**The idea in one sentence.** The decision is rarely about features; it is about where differentiation lives, total cost of ownership and control over the failure modes you will be paged for.

**Building intuition.** Think of a restaurant deciding whether to bake its own bread. If the restaurant is famous for its bread, baking in-house is the business. If bread is just a side, buying from a good bakery frees the kitchen for what customers actually come for. The same logic applies to infrastructure: build the parts where your product is different from competitors, and buy the parts where "good enough and reliable" is all you need. The second test is pager duty: if a component breaks at 3 a.m., can your team fix it, or must you open a vendor ticket and wait?

**A worked scenario.** A team runs semantic search over 200 million product vectors at a few thousand queries per second (QPS), with simple category filters. A managed vector database handles this well, and the team ships in six weeks instead of six months. Two years later the company also wants ads retrieval with business-rule filters (budget remaining, geo targeting, brand safety), item freshness measured in seconds, and 10^5 QPS across many tenants. The vendor charges per query, the bill grows faster than traffic, and the filter semantics cannot express the business rules. Now the team "assembles": it keeps an open-source index library (FAISS, ScaNN or an HNSW implementation) and builds its own serving and sharding layer around it. The first decision was right for its moment, and so is the second. A Staff engineer's job is to see the second moment coming and to have kept the exit cheap.

The diagram shows the main questions in the decision, in the order a strong candidate asks them.

```mermaid
flowchart TD
    A[Is this component a source of differentiation] -->|yes| B[Lean build or assemble]
    A -->|no| C[Does vendor pricing stay sane at our scale]
    C -->|no| B
    C -->|yes| D[Can we tolerate the vendor failure modes we will be paged for]
    D -->|no| B
    D -->|yes| E[Lean buy]
    E --> F[Plan the exit before entering]
    B --> G[Reuse open-source libraries inside our own serving layer]
```

**The cost formulas.** Total cost of ownership (TCO) for each option, over a horizon of $T$ years:

$$
\text{TCO}_{\text{build}} = C_{\text{eng}} \cdot N_{\text{FTE}} \cdot T + C_{\text{infra}} \cdot T + C_{\text{opportunity}}
$$

Here $C_{\text{eng}}$ is the fully loaded yearly cost of one engineer, $N_{\text{FTE}}$ is the number of full-time engineers needed to build and run the system, $T$ is the time horizon in years, $C_{\text{infra}}$ is the yearly hardware and cloud cost, and $C_{\text{opportunity}}$ is the value of what those engineers would have built instead.

$$
\text{TCO}_{\text{buy}} = C_{\text{license}}(\text{scale}) \cdot T + C_{\text{integration}} + C_{\text{exit}} + C_{\text{risk}}
$$

Here $C_{\text{license}}(\text{scale})$ is the yearly vendor fee, written as a function of scale because per-query or per-vector pricing grows with traffic; $C_{\text{integration}}$ is the one-time cost of wiring the vendor into your stack; $C_{\text{exit}}$ is the cost of leaving later; and $C_{\text{risk}}$ prices outages, security incidents or the vendor changing terms.

**Why the opportunity term matters.** Candidates often compare only the license fee with engineering salaries. The larger cost of building is usually $C_{\text{opportunity}}$: four engineers spending a year on a vector database are four engineers not improving ranking. Equally, the larger hidden cost of buying is usually $C_{\text{exit}}$.

**Points a strong candidate raises.**

- **Vector databases.** Buying is attractive for fewer than 1B vectors, standard filters and modest QPS. Building (on FAISS/ScaNN/HNSW libraries) wins when you need tight co-design with ranking (e.g., filtered ANN with business rules, freshness of seconds, custom quantisation, multi-tenant isolation at 10^5 QPS), or when per-query vendor pricing explodes at scale. The usual right answer is "assemble": open-source index libraries inside your own serving and sharding layer. See [Chapter 7](./07_ann_search_and_vector_indexing.md) for the index internals.
- **LLM APIs.** Buy to learn fast and to establish a quality ceiling; build (fine-tune and self-host open-weight models) once traffic is predictable, latency or cost dominate, data governance forbids egress (sending data outside the company), or you need distillation into small task models. Plan the exit before entering: keep prompts, evals and logging vendor-neutral.
- **Exit cost** is the most underestimated term. Proprietary query languages, embedded vendor-specific embeddings, and contracts with volume commitments all raise it.

**Comparing the options.**

| Option | Best when | Main hidden cost |
| --- | --- | --- |
| Buy | Commodity need, modest scale, speed to learn matters | Exit cost and pricing at scale |
| Build from scratch | Rarely justified | Opportunity cost of engineers |
| Assemble | Need co-design with ranking, large scale, custom filters | Owning serving, sharding and on-call |

**A common confusion.** "Buy" and "build" are not permanent identities. A good plan often buys first to learn what quality is achievable, then builds once the requirements are known. That path only works if the first step kept prompts, evals, logs and embeddings portable. An embedding produced by a vendor model and stored in your index ties every downstream system to that vendor; re-embedding a billion items is a real exit cost.

### 7. Research to production

**The idea in one sentence.** The funnel from paper to launch loses most ideas, and that is healthy; what matters is losing them cheaply.

**Building intuition.** Drug development is a useful picture. Thousands of compounds enter the pipeline, a handful reach patients, and each stage (lab, animal, small trial, large trial) is more expensive than the last. The industry survives because cheap early stages kill most compounds before the expensive later ones. An ML organisation works the same way: an offline replication costs a few engineer-weeks, an A/B test costs traffic and calendar time, and productionisation costs ongoing on-call and serving money. You want the bad ideas to die at the cheapest stage they can.

The diagram shows the five stages and the kill exit at each.

```mermaid
flowchart LR
    P[Paper or idea] --> S1[1 Offline replication]
    S1 --> S2[2 Cost model]
    S2 --> S3[3 Shadow or counterfactual eval]
    S3 --> S4[4 A/B test]
    S4 --> S5[5 Productionisation]
    S1 -->|kill| K[Documented learning]
    S2 -->|kill| K
    S3 -->|kill| K
    S4 -->|kill| K
```

**The five stages.**

1. **Offline replication** on your data with your baseline properly tuned. A surprising fraction of published gains vanish against a strong baseline, because papers often compare against an under-tuned one.
2. **Cost model** before engineering: latency budget, GPU hours, feature availability at serving time. A model that needs a feature only available in a nightly batch cannot serve real-time requests.
3. **Shadow or counterfactual evaluation** to check online feasibility and offline-online correlation. Shadow mode runs the new model on live traffic without showing its results; counterfactual evaluation estimates online impact from logged data (see [Chapter 1](./01_probability_statistics_and_experimentation.md)).
4. **A/B test** with a pre-registered primary metric, guardrails and duration; power analysis done beforehand. Pre-registering means writing down the success metric before seeing results, so nobody can pick the metric that happened to move.
5. **Productionisation**: monitoring, fallback, ownership, retraining cadence.

Each stage has an explicit kill criterion. The leader's job is to make killing an idea a normal, celebrated outcome rather than a career risk.

**A worked scenario.** A team is excited about a new sequential recommendation architecture from a recent paper that reports a large offline gain. Stage 1: after re-tuning the existing baseline (learning rate, embedding size, negative sampling), the paper's gain on internal data shrinks to a small fraction of what was reported. The kill criterion was "at least half the reported gain against a tuned baseline", so the idea stops here after three weeks. The useful by-product is that the re-tuned baseline itself ships, giving a real win. The team writes a short note on why the idea did not transfer. In the next quarterly review, the director names this as a good outcome. That public recognition is what makes the next team willing to kill their own idea early instead of pushing a weak one to A/B.

**Why it matters in practice.** Without explicit kill criteria, ideas drift forward through sunk-cost momentum: "we have already spent two months, let's just A/B it". A/B slots are scarce, and each weak test delays a strong one.

**A common confusion.** Killing an idea is not the same as wasting the work. If each stage produces documented learning (a tuned baseline, a cost model, a measured offline-online correlation), the organisation gets smarter even when nothing launches.

### 8. Making bets under uncertainty

**The idea in one sentence.** Treat a research bet as a portfolio of staged options rather than a binary yes/no.

**Building intuition.** A venture capitalist rarely writes one huge cheque on day one. They fund a seed round, learn whether the product works, and only then fund a bigger round. Each small cheque buys the right, but not the obligation, to invest more later. That right is called an *option*. A Staff+ leader handles risky technical bets the same way: spend a little to learn, then decide whether to spend more.

**The formulas.**

$$
\text{EV}(\text{bet}) = \sum_{s} p_s \cdot V_s - C_{\text{stage}} \quad\text{and}\quad \text{Value of option} = \max(0,\ \text{EV after learning}) - \text{cost of learning}
$$

Here $s$ ranges over possible outcomes (for example "works well", "works partly", "fails"), $p_s$ is the probability of outcome $s$, $V_s$ is the value delivered if that outcome happens, and $C_{\text{stage}}$ is the cost of the stage being funded. In the second formula, "EV after learning" is the expected value of continuing once the stage's results are known, and the $\max(0, \cdot)$ captures that you can always walk away: if what you learn makes the bet look bad, you stop and lose only the cost of learning.

**A small worked example.** Suppose a full replacement project costs 10 units and has a 30% chance of delivering 40 units of value and a 70% chance of delivering 0. Committing upfront gives $\text{EV} = 0.3 \cdot 40 + 0.7 \cdot 0 - 10 = 2$. Now stage it: a pilot costing 1 unit reveals which world you are in. If the pilot is good (30% of the time), you pay the remaining 9 units and get 40, netting 31. If it is bad, you stop. The staged expected value is $0.3 \cdot (40 - 9) + 0.7 \cdot 0 - 1 = 9.3 - 1 = 8.3$. Learning first is worth far more than committing blind, because the $\max(0, \cdot)$ lets you avoid paying 9 units in the 70% of worlds where the bet fails.

**Staging converts an irreversible bet into a sequence of reversible ones.** For generative retrieval (see [Chapter 9](./09_generative_retrieval.md)), a sensible staging is shown below.

```mermaid
flowchart TD
    S1[Stage 1: two-month offline study on a sub-corpus with semantic IDs] --> G1[Recall at matched latency and cold-start OK]
    G1 -->|no| K[Kill and document]
    G1 -->|yes| S2[Stage 2: add as extra candidate source in multi-source retrieval]
    S2 --> G2[Online lift and refresh time OK]
    G2 -->|no| K
    G2 -->|yes| S3[Stage 3: consider replacing dense retrieval]
```

1. A two-month offline study on a sub-corpus with semantic IDs, measuring recall@k against the dense baseline and cold-start item behaviour.
2. Using generative retrieval as an *additional candidate source* in the existing multi-source retrieval, which is cheap and reversible.
3. Only then considering replacement.

Kill criteria: recall at matched latency below the dense baseline by more than X, or index refresh for new items worse than Y hours. (X and Y are set by the team before the study starts, from product needs.)

**One-way and two-way doors.** Distinguish one-way doors (data schema of logging, public APIs, vendor contracts, deprecation of a stack) from two-way doors (model architecture, a feature, a ranking weight). Spend deliberation on the former; move fast on the latter. A one-way door is hard to reverse: once two years of logs are written in a schema that drops a field, you cannot recover that field. A two-way door can be undone with a rollback.

| Decision | Door type | How to treat it |
| --- | --- | --- |
| Logging data schema | One-way | Review widely, design for future needs |
| Public API contract | One-way | Version carefully, slow down |
| Vendor contract with volume commitment | One-way | Negotiate exit terms first |
| Deprecating a serving stack | One-way | Stage the migration, keep rollback |
| Model architecture change | Two-way | A/B test and move fast |
| New feature or ranking weight | Two-way | Ship behind a flag |

**A common confusion.** Staging is not the same as being timid. The staged plan above can move faster in total, because each stage has a clear go or no-go gate, and nobody needs to argue for months about a full replacement before any evidence exists.

### 9. Communicating with executives

**The idea in one sentence.** Executives buy outcomes, risk reduction and optionality, in their own units, so your job is to translate model results into those units honestly.

**Building intuition.** Imagine explaining a car engine upgrade to someone buying a delivery fleet. They do not care about compression ratios; they care about fuel cost per delivery, breakdown risk and whether the upgrade locks them into one supplier. An executive hearing "NDCG@10 went up 1.2%" is in the same position. NDCG@10 is a ranking-quality metric that only ML people read fluently (see [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md)). You need to carry the number through a chain of translations until it lands in money, risk or options.

The diagram shows the translation chain.

```mermaid
flowchart LR
    A[Model metric: NDCG at 10 up 1.2 percent offline] --> B[Product metric: long clicks up 0.4 percent in A/B]
    B --> C[Business metric: sessions per user up about 0.15 percent]
    C --> D[Money: about X dollars annualised]
    D --> E[Net of serving, people and on-call cost]
```

**How to translate.**

- Model metric → product metric → business metric. "NDCG@10 +1.2% offline → +0.4% long clicks in A/B → about +0.15% sessions per user → about X dollars annualised." Notice that each step shrinks the number; offline gains rarely transfer one-for-one.
- Always give a range and a confidence, and name the assumption that drives the range. For example: "between 2 and 5 million USD per year, most likely about 3; the range depends mainly on whether the effect persists beyond the six-week test".
- ROI should include the cost side honestly: serving cost, headcount, on-call load.

**The ROI formula.**

$$
\text{ROI} = \frac{\Delta \text{Revenue}_{\text{annual}} - \Delta \text{Cost}_{\text{serving}} - \Delta \text{Cost}_{\text{people}}}{\Delta \text{Cost}_{\text{serving}} + \Delta \text{Cost}_{\text{people}}}
$$

Here $\Delta \text{Revenue}_{\text{annual}}$ is the extra yearly revenue attributed to the change, $\Delta \text{Cost}_{\text{serving}}$ is the extra yearly compute cost (for example, larger GPUs for a bigger model), and $\Delta \text{Cost}_{\text{people}}$ is the extra yearly headcount and on-call cost to build and run it. The numerator is net gain; the denominator is what you spent.

**A small worked example.** A new ranker adds 3 million USD of annual revenue. It needs 0.5 million USD more serving per year and two engineers costing 0.5 million USD per year in total to maintain. Then $\text{ROI} = (3 - 0.5 - 0.5) / (0.5 + 0.5) = 2 / 1 = 2$, that is, every dollar spent returns two dollars of net gain. If you had quietly left out the people cost, you would have reported $(3 - 0.5)/0.5 = 5$, which an experienced finance partner will catch, and your credibility will not recover quickly.

**The one-page exec memo.** It has, in this order:

1. The decision being requested.
2. The recommendation.
3. The two alternatives.
4. The money.
5. The risks and how they are bounded.
6. What you will report back and when.

Executives remember the first sentence and the number. So put the ask in the first sentence and make the number the honest midpoint, with the range next to it.

**A worked scenario.** A Staff engineer wants funding for the shared embedding service. A weak memo opens with three paragraphs on the architecture. A strong memo opens: "I am asking for four engineers for two quarters to build a shared embedding service; I recommend we do it now because it cuts duplicated GPU spend by about 1.5 million USD per year and unblocks the ads calibration work." The alternatives section names "do nothing" and "let each team keep its own service", each with its cost. The risk section says the migration could slip by a quarter, bounded by migrating the smallest surface first. The final line commits to a progress report at the end of Q2.

**A common confusion.** Simplifying is not the same as hiding uncertainty. Executives can handle a range; what they cannot handle is a single confident number that later turns out to be wrong.

### 10. Disagreement and escalation

**The idea in one sentence.** A good escalation is a joint document that asks the right person for a decision early, and escalation is not failure; *late* escalation is.

**Building intuition.** Two surgeons disagreeing about an operation do not each go separately to the chief with their own story. They write down the patient's situation, the two options and the evidence for each, and ask the chief to decide. The chief can decide in ten minutes because the work of framing is already done. Leaders escalating a technical disagreement should do the same.

**What a good escalation contains.** A good escalation is a joint document, written by both parties, stating:

- the shared goal;
- the options;
- each side's strongest argument (written so the other side agrees it is fair);
- the decision needed, from whom, by when.

The diagram shows the decision process.

```mermaid
flowchart TD
    A[Disagreement on a technical direction] --> B[Voice it with evidence to the other party]
    B --> C[Resolved between us]
    C -->|yes| D[Commit and move on]
    C -->|no| E[Write a joint doc: goal, options, strongest arguments]
    E --> F[Ask named decider for a decision by a date]
    F --> G[Decision made]
    G --> H[Disagree and commit wholeheartedly]
    H --> I[Review outcome without blame]
```

**Disagree and commit.** "Disagree and commit" requires that the disagreement was actually voiced with evidence and that the commitment is wholehearted, including not saying "I told you so" when it fails. Silent disagreement followed by half-hearted execution is the worst outcome: the decision gets neither the debate it needed nor the effort it deserved.

**A worked scenario.** The ads ranking lead wants to move to a single multi-task model shared with organic recommendations; the recommendations lead fears that ads objectives will degrade organic quality. They argue in design reviews for six weeks while both teams wait. A Staff engineer suggests a joint document instead. Both leads write it together in two days: the shared goal (one maintainable ranking stack by year-end), option A (shared model with per-task heads), option B (separate models sharing embeddings only), the strongest argument for each, and a request for the VP of engineering to decide by the next planning review. The VP picks option B with a revisit after two quarters. The ads lead commits fully, and when option B later shows a modest duplication cost, nobody re-litigates; they bring the data to the scheduled revisit.

**Why it matters in practice.** The six weeks of waiting in the scenario cost more than either option's downside. Interviewers probe for whether a candidate escalates too late (letting teams stall) or too early (escalating before talking to the other party). The healthy pattern is: talk directly first, escalate jointly and promptly if that fails.

**A common confusion.** Escalating is not "going over someone's head". When both parties write the document together and agree to ask the same decider, it is a shared request for a decision, not a complaint.

### 11. Incident leadership

**The idea in one sentence.** In an ML incident, the leader separates roles, mitigates before diagnosing, keeps quantifying impact, and finishes with a blameless postmortem that changes the system rather than asking people to be more careful.

**Building intuition.** For ML systems, incidents are often silent: a feature pipeline null-fills (silently replaces missing values with nulls or defaults), calibration drifts (predicted probabilities stop matching real rates), or the auction overspends. Nothing crashes, no error rate spikes, and the dashboards stay green while the product quietly gets worse or money leaks. A fire brigade analogy helps: when a building is burning, the first job is to get people out and stop the spread, not to find out which wire sparked. Investigation comes after the fire is out.

**What strong incident leadership does.**

- **Separates roles.** An *incident commander* coordinates and makes calls, a *communications* lead keeps stakeholders updated, and *operations* engineers do the hands-on work. One person trying to do all three does each badly.
- **Prioritises mitigation over diagnosis.** Roll back to the last good model, or flip a kill switch to a fallback ranker, then investigate.
- **Quantifies impact continuously.** How many users, how much revenue, how much overspend, and is it still growing?
- **Produces a blameless postmortem** whose action items change the *system* (e.g., feature distribution monitors with automatic model rollback) rather than ask people to be more careful.

The diagram shows the flow of a well-run ML incident.

```mermaid
flowchart LR
    A[Silent symptom: metric drift or overspend] --> B[Declare incident, assign roles]
    B --> C[Mitigate: rollback or kill switch to fallback ranker]
    C --> D[Quantify impact continuously]
    D --> E[Diagnose root cause]
    E --> F[Blameless postmortem]
    F --> G[System fix: monitors and automatic rollback]
```

**A worked scenario.** On a Friday evening, an upstream team renames a column in a user-activity table. The ranking model's "recent clicks" feature silently becomes zero for every user. Click-through drops gradually over the weekend, and ads spend shifts towards low-quality placements because calibration is now off. On Monday an analyst notices. The Staff engineer on call declares an incident and names an incident commander, a communications owner (who updates ads sales and the product director every hour) and two operations engineers. Within 20 minutes they roll back to Thursday's model, which used a cached copy of the feature, and impact stops growing. Only then do they trace the rename. The postmortem does not conclude "upstream teams must tell us about schema changes". Instead it adds three system changes: a monitor that alerts when any feature's distribution shifts sharply between training and serving, automatic rollback when the monitor fires on a top-ten feature, and a schema contract test in the upstream pipeline.

**Why "be more careful" fails.** People are already trying to be careful; incidents happen anyway because systems allow mistakes to pass silently. An action item that depends on human vigilance will fail again the next time someone is tired or new. An action item that adds a monitor, a contract or an automatic rollback works every time.

**A common confusion.** Blameless does not mean nobody is accountable. It means the postmortem asks "what about our system allowed this?" instead of "who did this?", so that people report problems early and honestly. See [Chapter 22](./22_production_ml_systems.md) for monitoring and drift detection in production.

### 12. Raising the bar

**The idea in one sentence.** Bar-raising means making the people and processes around you better, and the scope of that effect is what separates Staff from Principal.

**Building intuition.** A good coach improves individual players; a great club director changes how the whole academy trains, so that players improve even when the director is not in the room. Staff engineers are usually the coach. Principal engineers are expected to be the director.

**Staff versus Principal.** Bar-raising at Staff is visible in design reviews, interview calibration and mentoring. At Principal it is visible in the org's norms:

- the default experiment template includes guardrails;
- every model has an owner and a fallback;
- promotion packets reward killed projects with good learning.

The diagram shows how individual actions become organisational norms.

```mermaid
flowchart LR
    subgraph Staff
    A[Sharp design review comments] --> B[Better individual designs]
    C[Mentoring specific engineers] --> D[Engineers who lead their own projects]
    end
    subgraph Principal
    E[Guardrails in default experiment template] --> F[Every team runs safer tests]
    G[Owner and fallback required for every model] --> H[Fewer orphaned models in incidents]
    I[Promotion rewards killed projects] --> J[Ideas die cheaply and honestly]
    end
```

**What interviewers look for.** Strong candidates can name specific people they grew and the specific behaviours that changed. "I mentored many engineers" is weak. "I mentored Priya on experiment design; six months later she was the one catching underpowered tests in other teams' reviews" is strong, because it names a person, a behaviour and evidence that the behaviour spread.

**A worked scenario.** A Principal engineer notices that three of the last five incidents involved models nobody clearly owned. Rather than fixing each one, she proposes a rule: a model cannot be deployed without a named owning team and a tested fallback. She adds the check to the deployment pipeline so it is enforced automatically, and presents the incident data at the engineering all-hands to explain why. A year later, orphaned-model incidents have stopped, and new engineers assume the rule has always existed. That invisibility is the sign of a norm that took hold. It connects directly to the system-level fixes in Section 11.

**A common confusion.** Raising the bar is not the same as being the harshest reviewer. A reviewer who blocks everything slows the org; a bar-raiser makes the expected standard clear and easy to meet, through templates, checklists and examples.

### 13. Responsible AI

**The idea in one sentence.** Search, reco and ads systems allocate attention and money at population scale, so their harms are statistical and invisible per-user, and the leader's job is to make those harms measured and owned.

**Building intuition.** A single biased hiring manager harms the candidates they meet, and those candidates can often tell. A ranking system that is slightly biased harms millions of people by a tiny amount each, and no individual can see it: a creator only sees that their video got fewer views, not that videos like theirs are systematically shown less. The harm only shows up in aggregate statistics. That is why it must be measured deliberately, because nobody will report it.

**What a Staff+ leader should be fluent in.**

| Risk | What it means | Example in discovery systems |
| --- | --- | --- |
| Disparate exposure | Some groups of creators or advertisers get systematically less visibility | Small creators rarely reach the first page |
| Discriminatory ad delivery | Optimisation for predicted response can skew delivery by protected attributes, even with neutral targeting | A job ad targeted to everyone is mostly shown to one gender because the model predicts higher response |
| Engagement versus wellbeing | Maximising clicks or watch time can promote content that is bad for users | Late-night autoplay of outrage content |
| Feedback loops and popularity bias | Popular items get shown more, collect more clicks, and look even better to the model | New items never get enough exposure to be learned |
| Privacy | Consent, retention, membership inference in embeddings | An attacker infers that a user was in the training data from their embedding |
| LLM-specific risks | Hallucinated product claims, prompt injection through indexed content | A product page hides instructions that hijack an LLM shopping assistant |

A few terms explained. *Neutral targeting* means the advertiser did not choose any protected attribute; the skew comes from the delivery model alone. *Membership inference* is an attack that tests whether a specific record was in the training data. *Prompt injection through indexed content* happens when text inside a retrieved document is read by an LLM as instructions. See [Chapter 33](./33_responsible_ai_fairness_and_llm_security.md) for the technical details and [Chapter 15](./15_computational_advertising.md) for ad delivery.

**The key leadership move.** Make these risks *measured and owned*, with metrics and launch gates, rather than handled by ad hoc review. The diagram contrasts the two approaches.

```mermaid
flowchart TD
    subgraph AdHoc
    A1[Launch candidate] --> A2[Occasional manual review if someone remembers]
    A2 --> A3[Harm found by press or regulators]
    end
    subgraph MeasuredAndOwned
    B1[Launch candidate] --> B2[Exposure, delivery and privacy metrics computed automatically]
    B2 --> B3[Launch gate with thresholds]
    B3 -->|pass| B4[Ship with a named owner monitoring]
    B3 -->|fail| B5[Fix or escalate with joint doc]
    end
```

**A worked scenario.** An ads team launches a model that improves conversion for job ads. Targeting is unchanged and neutral. Three months later an external audit finds that senior engineering job ads are shown to men far more than women, because the model learned that men clicked such ads more in historical data. The leader's response has two parts. Short term: apply a delivery constraint for employment, housing and credit ads and notify legal. Long term, and this is the Staff+ move: add a delivery-skew metric for protected categories to the standard launch dashboard, set a threshold that blocks launch, and assign a named owner for the metric. Future launches are checked automatically, instead of relying on another audit to catch the next case.

**Trade-offs.** Fairness constraints and wellbeing guardrails usually cost some short-term engagement or revenue. A leader should state that cost openly, in the executive language of Section 9, rather than pretending it is zero. Regulatory, reputational and long-term user-trust risks are part of the ROI calculation, even when they are hard to quantify.

### Key takeaways

- Staff and principal roles differ by archetype and by scope of leverage; impact is measured by how much better other teams and decisions become, not by personal output.
- A credible roadmap sequences foundations, then consolidation, then bets, and ships something that pays for itself every half so it survives a reorg or a budget cut.
- Build vs buy turns on differentiation, total cost of ownership and control over failure modes; exit cost is the most underestimated term, and "assemble" is often the right answer.
- Research reaches production through staged gates with explicit kill criteria; killing ideas cheaply, and celebrating it, is a leadership outcome.
- Stage risky bets as options, spend deliberation on one-way doors and move fast on two-way doors.
- Talk to executives in their units: a translated metric chain, an honest range, a full-cost ROI and a one-page memo with the ask in the first sentence.
- Escalate jointly and early, then disagree and commit wholeheartedly; in incidents, mitigate first and fix the system, not the people.
- Raise the bar through norms that outlive you, and make responsible-AI risks measured and owned through metrics and launch gates.

## Question bank

Leadership questions are evaluated on evidence, not eloquence. Every model answer below gives the anatomy of a strong answer first, then an example narrative; interviewers should use the follow-ups to test whether the candidate's own story has that anatomy.

### Foundations

#### Q24.1 — The most ambiguous problem you owned
`Level: Foundations` · `Type: Strategy` · `Time: ~15 min`

**Ask:** "Tell me about the most ambiguous technical problem you have owned in the last three years — one where, at the start, it was not even clear what the right question was."

**Listen for:**

- How they converted ambiguity into a framed problem: hypotheses, measurements, a decision.
- Whether they chose the problem or were assigned a well-framed one.
- Explicit scoping decisions, including what they decided *not* to solve.
- A measured outcome and a credible counterfactual.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy of a strong answer.**

1. **Stakes:** why the problem mattered in business terms, and why nobody owned it.
2. **Framing work:** the candidate's first weeks are about measurement, not modelling — instrumenting, decomposing a metric, building a diagnostic.
3. **A decision point** with real alternatives and the evidence used to choose.
4. **Scope cuts:** what they explicitly deferred and why.
5. **Outcome** with numbers, plus what would have happened without them.
6. **Self-critique:** a specific thing they would do differently.

**Example narrative.** "Our feed's 28-day retention had declined about 1.5% over two quarters while every launched ranking experiment had been positive on short-term engagement. Nobody owned the gap: ranking owned engagement, growth owned retention. I proposed to spend six weeks diagnosing before anyone touched a model. I decomposed retention by cohort and surface, and built a long-term holdout — 1% of users frozen on the ranker from six months earlier. The holdout showed that cumulative launches had lifted sessions but reduced retention for new users specifically, because our click-optimised objective over-served sensational short content in the first week.

"The alternatives were: (a) add a retention term into the ranking objective directly, (b) build a surrogate long-term-value model and use it as a guardrail, (c) do nothing and attribute decline to seasonality. (a) was attractive but retention labels are 28 days delayed and very noisy; I estimated we would need roughly 10x the traffic of a typical test to detect a 0.2% retention effect. I chose (b): train a surrogate predicting 28-day return from first-week behaviour, validated on historical experiments where we had both. It correlated at about 0.7 with realised retention deltas across 40 past experiments. We made it a launch guardrail. Two of the next five ranking launches were blocked by it, and the new-user retention trend reversed in about a quarter.

"What I deferred: per-user wellbeing modelling — too ambiguous for that half. What I'd change: I kept the holdout too small; at 1% our long-term readouts had wide intervals, and I spent political capital arguing about noise that a 3% holdout would have avoided."

Why it is strong: the candidate created the problem definition, chose measurement first, had real alternatives with a quantitative reason, and a non-trivial regret.

</details>

**Follow-ups:**

- "Who disagreed with spending six weeks on diagnosis, and how did you get the time?" — expect a concrete negotiation, not "everyone agreed".
- "How did you validate the surrogate wasn't just learning engagement again?" — expect thinking about surrogate index validity across experiments.
- "What is still unsolved there?"

**Red flags:**

- The "ambiguity" was a well-specified project with a tight deadline.
- No measurement phase; jumped straight to a model.
- Outcome is "the team was happy" with no numbers.

#### Q24.2 — Operating one level up
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Describe the scope of your current role. Then tell me concretely what you would be doing differently if you were operating one level above where you are now."

**Listen for:**

- An accurate, non-inflated description of their scope (teams, systems, time horizon).
- A model of the next level that is about *problems chosen and decisions made*, not more hours or more code.
- Awareness of their own gaps.
- Evidence they are already doing some of it.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** A strong answer states scope in verifiable terms (number of teams, systems, revenue or traffic influenced, time horizon), describes the next level as a change in the *kind* of work, and gives a specific example where they have already stretched into it, plus a gap they are working on.

**Example narrative (Staff aiming at Principal).** "I'm tech lead for ads ranking: four teams, roughly 30 engineers, the CTR, CVR and calibration models plus the serving path into the auction. My horizon is about 12-18 months: I own the ranking roadmap and I'm the approver for model launches.

"Operating at Principal would mean three changes. First, my unit of analysis would be the advertiser and user marketplace, not ranking: today I optimise predicted value given the auction, but I don't own how auction design, pacing and ranking interact — and that's where the biggest inefficiencies are, e.g., our pacing system and our calibration both correct for the same bias, and they fight. Second, I would be setting the agenda with the VP rather than responding to it: proposing which two bets the ads org makes in the next three years. Third, I'd measure myself by decisions in other orgs: whether organic reco and ads share user embeddings, for instance.

"Where I've already stretched: I wrote the proposal to unify calibration between ranking and pacing; it's approved and staffed in another org. My gap: I've never owned a decision that was a one-way door at company scale, and my exec communication is still too detailed — my VP told me my memos answer questions nobody asked."

</details>

**Follow-ups:**

- "Who at your company operates at that next level, and what do they do that you don't?"
- "What would you stop doing if promoted?" — expect a real list (e.g., stop being launch approver for every model).

**Red flags:**

- Next level described as "bigger projects" or "more people".
- Inflated scope that collapses under one probing question.

#### Q24.3 — Changing your mind
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Tell me about a time you held a strong technical position and changed your mind. What changed it?"

**Listen for:**

- A position that was genuinely held and defended, not a trivial preference.
- The specific evidence or argument that moved them.
- How they communicated the reversal, especially to people they had convinced.
- Whether they updated their *process*, not only the conclusion.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** The position, why they held it (with reasons a reasonable person would accept), the disconfirming evidence, the reversal communicated publicly, and the lesson generalised into practice.

**Example narrative.** "I argued strongly that we should not deploy a cross-encoder re-ranker in product search: my latency model said we'd need about 40 GPUs per region for p99 under 80 ms on top-100 candidates, and I believed a better bi-encoder with hard negatives would capture most of the gain. A junior engineer ran a two-week experiment distilling the cross-encoder into a 6-layer model, re-ranking only the top 30, with early exit on confident pairs. It hit p99 of 35 ms on 9 GPUs and gave +2.1% NDCG@10 offline versus +0.6% for my improved bi-encoder. My cost model was wrong because I had assumed full-depth re-ranking of 100 candidates.

"I said so in the design review, in writing, and asked her to present. The process change: my cost models now include the cheapest plausible variant, not the naive one, and I require a one-week spike before rejecting an approach on cost alone."

</details>

**Follow-ups:**

- "What would it have taken to change your mind earlier?"
- "Tell me about a time you did *not* change your mind despite pressure, and were right."

**Red flags:**

- Can't think of one, or picks something trivial.
- Reversal driven purely by seniority of the other person.

#### Q24.4 — The design doc that changed a decision
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Tell me about a technical document you wrote that changed what your team or a neighbouring team decided to do. What was the decision before the doc, what was it after, and why did the document work?

**Listen for:**

- A named decision with a before and after, not "I wrote a lot of docs".
- The doc was written for a specific decision-maker and a specific meeting, not for posterity.
- Alternatives considered honestly, including the one the author did not prefer, with the strongest version of each.
- Evidence in the doc: a small experiment, a back-of-envelope cost or latency number, an offline replay.
- The candidate can say what feedback changed the doc between draft and decision.

<details markdown="1">
<summary>Model answer</summary>

A strong story has five parts, and the interviewer should be able to reconstruct each one.

**1. The decision and the default.** "The team was about to add a second-stage cross-encoder to the product search ranker; the default plan was to fine-tune a 300M-parameter model and serve it on GPUs for the top 200 candidates." Naming the default matters, because a doc that changes nothing is a status report.

**2. Why a document rather than a meeting.** The candidate recognised that the disagreement was about numbers people had not computed, and that a meeting would be won by whoever spoke most confidently. A good answer says something like "I needed the cost model on paper before anyone defended a position in public".

**3. The structure.** Strong docs at this level share a shape:

- One-paragraph context and the explicit question being decided ("Do we serve a cross-encoder at stage two this half, yes or no, and at what candidate depth?").
- Options, typically three, each in its strongest form. Including the option you dislike, argued well, is what earns trust.
- Evidence. For the example: the candidate ran an offline replay showing that NDCG@10 gains saturated at depth 50, not 200, and computed that cutting depth from 200 to 50 reduced GPU cost by roughly 4x for under 10 percent of the quality gain lost. One number that reframes the decision is worth more than ten pages.
- Risks and how each option would be reversed if wrong.
- A recommendation, clearly separated from the analysis, so a reader can disagree with the recommendation while trusting the analysis.

**4. What changed between draft and decision.** The best candidates say a reviewer found a hole: "The infra lead pointed out that p99 latency, not cost, was the binding constraint during peak, so I added a latency budget section and the recommendation moved from depth 100 to depth 50." This shows the doc was a tool for thinking with others, not a verdict.

**5. Outcome and the meta-lesson.** The team shipped at depth 50, the online test gained most of the projected lift, and the doc template was reused. The meta-lesson should be specific: "Put the reversible/irreversible distinction on page one" or "Write the question as a yes/no before you write anything else."

What separates levels: a Senior candidate describes a clear doc that got approved. A Staff candidate describes a doc that redirected a plan other people had already committed to, and explains how they pre-wired the key stakeholders before the review so nobody was surprised in the room. The thing nobody tells you is that the review meeting is where decisions are ratified, not made; the doc's real work happens in the one-to-one comment threads the week before.

</details>

**Follow-ups:**

- Who was the hardest reader to convince and what did you change for them?
- What did you deliberately leave out of the doc, and why?
- Has a document of yours ever failed to change a decision? What would you do differently?

**Red flags:**

- No identifiable decision; the doc "aligned everyone".
- Alternatives are strawmen.
- The candidate cannot recall a single number from the doc.
- Credit for the decision is claimed entirely by the author with no mention of reviewers.

#### Q24.5 — The positive A/B test you did not ship
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Tell me about a time an experiment you or your team ran came back positive on the headline metric and you argued against shipping it. What did you see, how did you convince people, and what happened?

**Listen for:**

- A specific mechanism for distrust: novelty effect, sample ratio mismatch, guardrail regression, metric gaming, logging change, segment harm.
- The candidate quantified the concern rather than appealing to taste.
- They proposed a path forward (longer holdout, fix, re-test), not just a veto.
- They acknowledge the cost of not shipping: lost lift, team morale, a manager's quarterly goal.

<details markdown="1">
<summary>Model answer</summary>

This question tests metric integrity under social pressure, which is the most common place good scientists quietly fail. A strong story has a concrete anomaly, a quantified argument, and a constructive resolution.

**A representative strong story.** A new candidate generator for a home feed showed +1.8 percent clicks per user over two weeks with a tight interval. The candidate was not the owner; they were reviewing the launch. Three things bothered them:

1. **Lift decayed over time.** Plotting daily treatment-minus-control showed +3 percent in week one and +0.9 percent in week two. A decaying curve is the signature of novelty: users click on unfamiliar items once. Extrapolating, the long-run effect could be near zero.
2. **A guardrail moved the wrong way.** Seven-day return rate was down 0.3 percent, not significant at the pre-registered threshold, but in the direction you would expect if users were clicking more and enjoying less.
3. **A mechanism explained both.** The new generator surfaced more clickbait-shaped thumbnails; dwell time per click had fallen about 12 percent.

**How they argued it.** Not "I have a bad feeling". They wrote a half-page note with the daily lift chart, the dwell-per-click drop and the return-rate point estimate, and framed a specific question: "Is the long-run effect positive?" They proposed a concrete test that would settle it: keep a 5 percent long-term holdout for six weeks, and in parallel ship a variant with a dwell-weighted objective. This reframed the disagreement from "ship or not" to "which experiment answers the question", which is much easier for a team to accept.

**The social part.** The owning team had a quarterly goal riding on the launch. The strong candidate talked to the tech lead privately before posting the note, offered to co-own the follow-up, and made it clear the generator's recall was valuable; the problem was what the ranker did with it. Credit for the eventual win went to the owning team.

**Outcome.** The six-week holdout showed clicks +0.4 percent and returns -0.4 percent. The dwell-weighted variant shipped instead and held +0.7 percent clicks with flat returns. The team adopted a standing rule: any feed launch shows the daily lift curve and dwell-per-click in its readout.

**What to listen for in weaker answers.** "The p-value was 0.06 so we didn't ship" is a rule being followed, not judgement. Equally weak is "I vetoed it" without a path to yes. Other good anomalies candidates cite: sample ratio mismatch (for example 50.4/49.6 on 10 million users is roughly 25 standard errors off and means the assignment or logging is broken), a win concentrated in one platform due to a client bug, or a ranking change that improves CTR by moving ads below the fold. See [./21_evaluation_metrics_and_the_online_offline_gap.md](./21_evaluation_metrics_and_the_online_offline_gap.md) and [./01_probability_statistics_and_experimentation.md](./01_probability_statistics_and_experimentation.md) for the statistics.

</details>

**Follow-ups:**

- What would have made you change your mind and support shipping immediately?
- How did you protect the relationship with the owning team?
- Did the rule you introduced ever block something that should have shipped?

**Red flags:**

- No technical mechanism; distrust is purely intuitive.
- The candidate "won" and the other team looks foolish in the retelling.
- Cannot articulate what shipping late cost.

### Depth

#### Q24.6 — Disagreement with a peer on architecture
`Level: Senior` · `Type: Strategy` · `Time: ~15 min`

**Ask:** "Tell me about a significant technical disagreement with a peer at your level or above, where you could not simply overrule them. How was it resolved, and would you resolve it the same way today?"

**Listen for:**

- Steel-manning: can they state the other side's best argument?
- A resolution mechanism: data, experiment, shared principles, or a structured escalation.
- Timeliness of escalation and joint framing.
- Relationship intact afterwards.
- Disagree-and-commit if they lost.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** The two positions stated fairly; the shared goal; how they reduced the disagreement to a testable question or a principle; what was escalated, to whom, in what form; the outcome; the relationship afterwards; and an honest assessment.

**Example narrative.** "The search tech lead wanted the new user-embedding service to produce one embedding per user consumed by search, feed and ads. I led feed ranking and argued for surface-specific towers on a shared backbone, because feed engagement and search intent have different temporal dynamics — feed benefits from long-term interests, search from session intent.

"His strongest argument was operational: one embedding means one freshness SLA, one privacy review, one set of monitors, and consumers can't diverge. Mine was quality: in an offline study, a single shared embedding lost about 3% recall@100 on feed relative to a feed-specific tower.

"We wrote a joint doc with both options and agreed on the decision criterion: if surface-specific heads recover more than 2% recall at less than 20% extra serving cost, we do heads; otherwise single embedding. We ran it: heads recovered 2.6% recall at 12% cost. We shipped a shared backbone with lightweight per-surface heads, which took his operational point — one pipeline, one privacy review — and my quality point.

"What I'd do differently: I spent three weeks arguing in comments before proposing the joint doc. The decision criterion should come first; it converts a status argument into an experiment."

</details>

**Follow-ups:**

- "Suppose the experiment had come out 1.8% recall. What then?" — expect commitment to the pre-agreed criterion.
- "When would you have escalated, and to whom?"
- "Tell me about a disagreement you lost."

**Red flags:**

- The other party is portrayed as incompetent.
- Resolution by escalation as a first resort, or by attrition.
- No evidence of committing after losing.

#### Q24.7 — Saying no to a powerful stakeholder
`Level: Senior` · `Type: Strategy` · `Time: ~15 min`

**Ask:** "A VP asks your team to 'put an LLM into search results by next quarter' because a competitor has. You believe it is the wrong priority. Walk me through what you actually do — and then tell me about a real time you said no to someone senior."

**Listen for:**

- Understanding the underlying need before refusing.
- A "no, and here is what we can do" alternative with a cost and timeline.
- Quantification of the opportunity cost.
- Respect for the decision rights of the VP.
- Real story with consequences.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** A strong "no" is really a re-scoping: find the goal behind the ask, show the cost of the request in the requester's units, offer an option that serves the goal, and leave the decision with the person who owns it — with your recommendation written down.

**For the hypothetical.** First find out what the VP wants: press coverage, defending against churn to the competitor, or a real quality gap? If it is a quality gap on long, conversational queries, the competitive need may be served by LLM query rewriting and LLM-generated relevance labels — offline, cheap, and shippable in a quarter — rather than generated answers in the results page, which carry hallucination, latency, cost and legal risk. I would bring a one-page memo: (1) what the competitor shipped and measured usage if knowable; (2) three options — generated answer module, LLM query understanding, LLM labelling for the ranker — each with cost, risk, time and expected metric impact; (3) what we would stop doing to staff each; (4) my recommendation. If the VP still wants the answer module, it is their call; I would then propose a bounded version — a small percentage of traffic, specific query classes, citations required, a kill switch, and a factuality guardrail.

**Example real narrative.** "Our CMO asked for a 'sponsored' slot in the first organic position of product search for a large partner. I estimated, from historical position-bias curves and a prior experiment, a 1.5-2% drop in search conversion — larger than the partner deal's revenue. I didn't say no; I showed the numbers and proposed the partner enter the regular auction with a reserve-price incentive. The CMO took a middle option: a labelled slot at position 3 for a fixed trial. We measured a 0.7% conversion drop, the deal was not renewed. In hindsight I'd have pre-registered the kill criterion with the CMO before the trial, not after — we spent a month debating whether 0.7% was acceptable."

</details>

**Follow-ups:**

- "The VP says: 'I hear you, do it anyway.' Now what?" — expect commit, bounded risk, written record.
- "How do you protect the team's roadmap while doing it?"

**Red flags:**

- Refusal without understanding the need, or capitulation without voicing cost.
- Treats the VP as an adversary.

#### Q24.8 — Leading a revenue-impacting incident
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** "Tell me about the most serious production incident you led in an ML system. Walk me through the first hour, minute by minute if you can, and then the postmortem."

**Listen for:**

- Mitigation before diagnosis (rollback, kill switch, fallback).
- Roles and communication cadence.
- Quantified impact during the incident.
- Root cause at the systemic level, not "a person made a mistake".
- Action items that changed the system and were verified.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** Detection (and how long it took — a key systemic lesson in ML incidents), declaration and roles, mitigation, impact quantification, diagnosis, recovery, blameless postmortem with systemic action items, and follow-through.

**Example narrative.** "At 09:40 our ads spend dashboard showed spend down 18% versus forecast. The CTR model had been pushed at 06:00 and had passed offline checks. I declared a SEV-1, took incident commander, assigned one engineer to communications — sales and finance updates every 30 minutes — and one to operations.

"Within 10 minutes we rolled back to the previous model; spend recovered within 20 minutes as caches expired. Only then did we diagnose. The new model was trained on data where an upstream team had changed a categorical feature's vocabulary: ad-format IDs were re-indexed. The training data and serving both used the new mapping — but our calibration layer was fitted on a slice from before the change. Predicted CTRs were systematically 30% low on video ads, so they lost auctions. Offline AUC was fine because AUC is invariant to monotone miscalibration within a slice; our launch checks didn't include calibration per segment.

"Impact: about 3.5 hours of under-delivery, a seven-figure revenue loss, plus over-delivery make-goods for some campaigns.

"Postmortem actions: (1) per-segment calibration (predicted/observed ratio by format, country, device) as a blocking launch check; (2) feature vocabularies versioned with the model artifact and a schema contract with the upstream team; (3) an automatic rollback trigger on spend-rate deviation beyond a threshold during the first two hours after a push; (4) staggered rollout with a 5% canary. We verified (3) in a game-day three weeks later. Detection time, not mitigation, was our real weakness: three and a half hours from push to detection."

</details>

**Follow-ups:**

- "Why didn't the canary catch it?" — expect analysis of canary sensitivity on revenue metrics with high variance.
- "How did you decide when to declare all-clear?"
- "Which action item didn't get done, and why?"

**Red flags:**

- Diagnosis before mitigation.
- Root cause is a person.
- Action items are "be more careful" or "add more tests" without specificity.

#### Q24.9 — Research to production
`Level: Senior` · `Type: Strategy` · `Time: ~15 min`

**Ask:** "Tell me about an idea you took from a paper or internal research all the way to a production launch. Where did it nearly die, and what did you change from the paper?"

**Listen for:**

- Replication against a strong in-house baseline.
- A cost model before engineering investment.
- Specific adaptations required for production (latency, freshness, features available at serving time).
- Online-offline gap discussion.
- Kill criteria at each stage.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** The selection rationale (why this paper, why now), replication results against tuned baselines, cost model, the adaptations, the near-death moment, the launch metrics, and what the team learned about its own funnel.

**Example narrative.** "We took the ESMM idea — modelling CVR over the entire impression space as pCTCVR = pCTR × pCVR — into our app-install ads. Offline replication showed +1.8% AUC on CVR over our click-space model, but when we replicated with our *tuned* baseline that already used importance weighting the gain shrank to +0.4%.

"It nearly died there. What saved it was not AUC but calibration: our click-space CVR model was over-predicting by 25% on low-CTR placements because of sample selection bias, which mattered for oCPA bidding. ESMM's calibration on those placements was within 5%. We reframed the success metric from AUC to advertiser cost-per-action error, which is what the bidding system actually consumes.

"Adaptations: conversions arrive with a delay up to 7 days, so we added a delayed-feedback correction; and we shared embeddings with the CTR tower but gave CVR its own sparse features for post-click signals. The A/B: +3.1% advertiser conversions at equal spend, and CPA target-hit rate up from 71% to 79%. Lesson: our offline evaluation used the wrong metric for the consumer of the score; we now define the evaluation metric with the downstream system owner before replication starts."

</details>

**Follow-ups:**

- "What did you kill in the same period, and at which stage?"
- "How did you convince the bidding team to accept a new score?"

**Red flags:**

- Paper results reported as if they transferred directly.
- No baseline tuning; no online-offline discussion.

#### Q24.10 — Growing someone else
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Tell me about someone whose career you materially changed. What specifically did you do, and how do you know it was you?"

**Listen for:**

- Specific behaviours that changed in the mentee.
- Deliberate interventions: scope assignment, feedback, sponsorship, not just "1:1s".
- Honest attribution.
- Bar-raising beyond individuals: review norms, interview calibration.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** Starting state with a specific gap, diagnosis of the gap, intervention (often handing over scope the candidate could have done faster themselves), feedback loop, outcome, and the counterfactual.

**Example narrative.** "A senior engineer on my team was the best modeller we had but wrote designs that got stuck in review for months. The gap was not technical: she wrote designs as proofs, not as decisions. I asked her to own the retrieval re-architecture — which I'd planned to lead — with me as reviewer only. I gave her one rule: every doc starts with the decision requested and the two alternatives. I reviewed her first two docs line by line, then stopped. I sponsored her to present at the director review. The re-architecture shipped in two quarters; she was promoted to Staff a year later and now leads the area.

"How I know it was partly me: she told me the 'decision first' rule changed how she worked, but she also had a strong manager. My counterfactual: she'd have got there, but likely a year later. The cost to me was a project I'd have enjoyed leading; that cost is the job."

</details>

**Follow-ups:**

- "Tell me about someone you failed to grow."
- "How have you changed your org's hiring or review bar?"

**Red flags:**

- Mentoring described only as answering questions.
- Takes full credit for someone else's promotion.

#### Q24.11 — The regression whose root cause lived in another team's system
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Describe a production quality or revenue regression in your system where the root cause turned out to be in a system you did not own. How did you find it, how did you get the other team to act, and what did you change so it could not happen silently again?

**Listen for:**

- A concrete symptom with numbers and a timeline.
- A bisection strategy: what was ruled out and in what order.
- Evidence packaged so the other team could verify it in minutes.
- A fix to the interface or contract, not only to the incident.
- No blame language; the other team is a partner.

<details markdown="1">
<summary>Model answer</summary>

This is the most common real Staff-track debugging story, because at scale most regressions cross ownership boundaries. A strong answer has four phases.

**Phase 1: Symptom and scoping.** Example: ads revenue per thousand impressions on one surface dropped 2.5 percent overnight with no model or config push on the candidate's side. Calibration plots showed predicted CTR was fine on average but compressed: high-pCTR ads were under-predicted, low ones over-predicted. That pattern points at features, not the label pipeline, because a label problem typically shifts the mean.

**Phase 2: Bisection.** The candidate lists hypotheses and what killed each:

- Model push? None in the window; served model hash unchanged.
- Traffic mix? Segment breakdown showed the drop in every country and platform, so not a marketing campaign.
- Features? Comparing the online feature log against the training feature distribution, one user-embedding feature had a cosine similarity to its previous-day value near 0.2 for almost all users, versus a normal 0.95. The embedding producer, owned by a user-modelling team, had retrained and re-versioned the embedding space but kept the same feature name. The ranker was consuming vectors from a rotated space it had never seen.

The skill to highlight: the candidate compared distributions at the boundary between systems rather than reading the other team's code. Boundary instrumentation is what makes cross-team debugging tractable.

**Phase 3: Getting action.** The candidate did not file a ticket saying "your embedding broke us". They sent the producer team a one-page note with the cosine-drift chart, the timestamp matching their deploy, and a proposed mitigation: pin the previous embedding version for this consumer for 48 hours. They framed it as "your retrain was legitimate; our contract did not say we needed a heads-up". The producer team rolled back the pointer within an hour. Revenue recovered the next day.

**Phase 4: Fixing the contract.** This is what separates Senior from Staff. Strong candidates describe structural fixes:

- Embedding features are versioned by space, not by name; a new space is a new feature, and consumers opt in.
- A consumer-side drift monitor on every upstream embedding: alert when mean day-over-day cosine falls below a threshold.
- A registry of downstream consumers so producers can see who to notify.
- Ranker retraining validates that serving and training feature versions match.

The thing nobody tells you is that the second incident of this class is far more damaging than the first, because by then leadership expects it to be solved. The contract fix is the real deliverable. See [./22_production_ml_systems.md](./22_production_ml_systems.md) for training-serving skew patterns.

</details>

**Follow-ups:**

- How long did detection take, and what would have cut it to minutes?
- What if the other team had refused to roll back?
- How do you prioritise this kind of contract work against roadmap features?

**Red flags:**

- The story ends with the incident resolved and no systemic change.
- Blame on the other team, or escalation to management as the first move.
- Vague bisection ("we looked at everything").

#### Q24.12 — Selling a migration nobody asked for
`Level: Senior` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Tell me about technical debt you got funded. How did you quantify its cost, what did you ask for, and how did you make sure the migration actually finished rather than leaving two systems running?

**Listen for:**

- A cost model in engineer-time, incidents, latency or lost experiment velocity, not "the code is ugly".
- A comparison of migration cost against the ongoing cost, with a payback period.
- An incremental plan with value delivered at intermediate milestones.
- An explicit decommissioning plan and a date for turning the old system off.

<details markdown="1">
<summary>Model answer</summary>

Debt gets funded when it is expressed in the currency leadership already manages: headcount, incidents, launch velocity, or compute. A strong story converts the pain into one of those and compares it to the migration cost.

**A representative strong story.** A recommendation team trained models from a hand-rolled feature pipeline that joined logs with features in a nightly batch job. Every new feature required edits in three places, and training-serving skew caused one or two incidents per quarter.

**The cost model.** The candidate measured rather than asserted:

- Feature onboarding: average 6 engineer-days per feature, about 40 features per year, so roughly 240 engineer-days per year, a little over one full engineer.
- Skew incidents: 6 in the past year, each costing about 4 engineer-days of investigation plus revenue impact; they estimated the two worst at a combined 0.3 percent of quarterly revenue for the surface.
- Experiment velocity: because new features took weeks, the team ran about 30 percent fewer ranking experiments than a peer team with a modern feature store.

Migration estimate: 3 engineers for 2 quarters, about 360 engineer-days, after which onboarding was projected at 1 day per feature. Savings: roughly 200 engineer-days per year on onboarding alone, so the payback period was under two years even before counting incidents and velocity. Including incident revenue, payback was well under a year. The candidate presented a range, not a point estimate, and said which assumption was shakiest.

**What they asked for.** Not "a rewrite". They asked for a specific team, a specific duration, and named milestones: logging features at serving time (which removes skew for new features immediately), then migrating the top 20 features by importance, then the long tail.

**Making it finish.** This is the part most answers skip and most migrations fail at. Strong candidates describe:

- Value at each milestone, so the project survives a reprioritisation halfway through.
- A rule that new features may only be added on the new path from a set date, which stops the old system growing.
- A dashboard of features remaining on the old path, reviewed weekly.
- A pre-agreed shutdown date for the old pipeline, with the on-call burden of the old system visible to leadership until then.
- Doing the last 10 percent themselves, since the long tail is always undesirable work.

**What separates levels.** A mid-level engineer argues debt on quality grounds. A Senior engineer brings numbers. A Staff engineer also changes the incentives so that new debt of the same kind cannot accumulate, and ties the work to a business outcome leadership already cares about, such as experiment velocity. See [./35_recsys_training_infrastructure.md](./35_recsys_training_infrastructure.md) and [./22_production_ml_systems.md](./22_production_ml_systems.md).

</details>

**Follow-ups:**

- Which assumption in your cost model was most wrong in hindsight?
- What did you drop from the roadmap to fund this, and who objected?
- What is the oldest system you know that is still waiting to be turned off, and why?

**Red flags:**

- Justification is aesthetic or about developer happiness alone.
- No decommissioning plan; two systems live indefinitely.
- A big-bang rewrite with value only at the end.

### Staff

#### Q24.13 — Build vs buy: the vector database
`Level: Staff` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "Three teams — search, feed and ads — each want vector retrieval. One wants to buy a managed vector database; one has a FAISS prototype; one wants to extend Elasticsearch. You are asked to make the call. How do you decide, and what do you decide?"

**Listen for:**

- Requirements gathered per team: corpus size, QPS, freshness, filters, latency, recall target, multi-tenancy.
- TCO including people, exit cost and on-call.
- Where differentiation lives and how ranking co-design affects the decision.
- A staged decision rather than a monolith.
- Organisational dimension: who owns it, how adoption is driven.

<details markdown="1">
<summary>Model answer</summary>

**Framework.** Gather requirements in a single table per consumer: corpus size, embedding dim, QPS peak, p99 latency budget, freshness (time from item creation to retrievable), filter complexity (e.g., geo, inventory, advertiser budget status), recall@k target, update rate, and isolation needs.

Typical numbers: search 200M docs, 768-d, 20k QPS, freshness minutes; feed 1B items, 128-d, 100k QPS, freshness seconds for new posts; ads 50M ads, strict filtering by budget/targeting that changes every few seconds, 50k QPS.

**Cost back-of-envelope.** 1B × 128-d float32 = 512 GB raw; with PQ at 64 bytes/vector, 64 GB plus graph or IVF overhead — a few dozen shards with replicas. Managed vendors priced per vector-hour and per query at 100k QPS can exceed the cost of 3-4 engineers maintaining an in-house service; at 10M vectors and 1k QPS the vendor is far cheaper.

**Differentiation.** Ads needs filtered retrieval with real-time eligibility; doing filtering post-hoc destroys recall when filters are selective. That argues for an in-house layer where filtering is co-designed with the index (partitioned indexes by eligibility, or filter-aware graph traversal). Feed's freshness of seconds requires streaming inserts — again a strong argument for owned infrastructure. Elasticsearch's dense support is adequate for hybrid lexical-plus-dense search at modest scale and keeps one system for search, but tends to be expensive and less tunable at very large scale.

**Decision.** Build a shared *retrieval service* that owns sharding, replication, streaming updates, filtering and observability, with *pluggable* open-source index libraries (HNSW, IVF-PQ, ScaNN-style). Do not build index algorithms. Allow search to stay on Elasticsearch hybrid for 12 months with an interface contract so migration is cheap later. Disallow the vendor for production paths at scale, but allow it for prototypes and small internal tools.

**Org.** One owning team, funded by contributions from consumers; a public SLO; consumers migrate when the service hits their requirements, not by mandate; exit criteria for the Elasticsearch exception. Kill criterion for the shared service: if after two quarters it cannot match the ads team's prototype recall at latency, ads keeps its own and we revisit.

**What a Principal adds:** sequencing with the embedding roadmap (who produces embeddings, versioning and re-indexing when the encoder changes — backfill of 1B embeddings is a multi-hour GPU job and must be a first-class operation) and the generative-retrieval bet, which might reduce the importance of ANN in three years.

</details>

**Follow-ups:**

- "How do you handle embedding model version changes without downtime?" — dual indexes, shadow traffic, atomic alias switch.
- "The ads director refuses to migrate. What now?"
- "What signal would make you reverse the decision in a year?"

**Red flags:**

- Decides by feature checklist alone.
- Ignores people cost or exit cost.
- Mandates migration without an SLO or funding model.

#### Q24.14 — A three-year roadmap for a recommendation platform
`Level: Staff` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "You've just become the technical lead for a recommendation platform serving several surfaces. Each surface has its own retrieval, ranking and feature pipelines, built over years. Sketch your three-year technical roadmap and explain the sequencing."

**Listen for:**

- Diagnosis first: what metrics and evidence describe the current state.
- Foundations before ambitions; experimentation and data quality early.
- Each phase pays for itself.
- Explicit non-goals and kill criteria.
- People and org considerations: who builds, who adopts, migration costs.

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis (first 60-90 days).** Measure: experiment velocity (ideas to A/B per quarter, time to readout), infra cost per 1k requests per surface, incident classes by root cause, offline-online correlation of key metrics, duplicated components. Typical finding: training-serving skew in features is the top incident cause; each surface re-implements user features; offline NDCG correlates poorly with online engagement.

**Year 1 — trustworthy foundations.**

- Point-in-time correct feature store with logged serving features ("log and wait") to kill skew.
- Experimentation: CUPED variance reduction, interleaving for ranking, long-term holdouts.
- A shared embedding and ANN retrieval service (see Q24.13).
- Deliverable that pays: skew incidents down, experiment throughput up — e.g., 2x tests per quarter at the same traffic thanks to variance reduction.

**Year 2 — consolidation.**

- A unified multi-stage ranking framework: common candidate-generation interface, common feature fetching, configurable per-surface models.
- Shared user representation (sequence model over cross-surface behaviour) with per-surface heads.
- Calibrated, multi-objective scores so that the surfaces with ads can blend organic and ads on a common value scale.
- Deliverable that pays: infra cost down 20-30% from deduplication; new surface launches in weeks.

**Year 3 — bets.**

- Generative retrieval or LLM-augmented retrieval as an additional candidate source.
- Long-term value optimisation (RL or surrogate-based) once long-term holdouts give reliable signal.
- LLM-based relevance and quality labelling at scale to reduce dependence on noisy engagement.

**Non-goals.** Rewriting serving infra that works; replacing every model with one foundation model; centralising all modelling in the platform team (surfaces own their objectives).

**Sequencing argument.** Bets in year 3 are unmeasurable without year 1 experimentation and unbuildable cheaply without year 2 consolidation. If the org can only fund one thing, fund experimentation quality — it compounds across every other decision.

**Risk.** Platform programmes die when consumers bear migration costs without benefit. Mitigate: platform team does the first migration for each surface; measure and publicise the win.

</details>

**Follow-ups:**

- "Budget is cut 30% in month 8. What do you cut?" — expect protection of compounding foundations, cutting year-3 bets.
- "How do you know at month 12 whether the roadmap is working?"

**Red flags:**

- Roadmap is a list of models.
- No diagnosis or metrics.
- Nothing ships value before year 2.

#### Q24.15 — Designing a cross-team platform
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** "You are building a shared user-embedding platform that search, recommendations and ads will consume. What are the hardest non-modelling problems, and how do you design the contract between your team and your consumers?"

**Listen for:**

- Versioning and compatibility of embedding spaces.
- Freshness SLAs and fallbacks.
- Privacy, consent and data governance across surfaces (ads vs organic).
- Ownership of objectives: avoiding the platform optimising for one consumer.
- Adoption strategy and measurement of platform value.

<details markdown="1">
<summary>Model answer</summary>

**Hard problems.**

1. **Embedding versioning.** A new encoder produces a new space; every downstream ANN index and every model using the embedding as a feature must be re-indexed or retrained. Contract: embeddings are versioned; the platform serves at least two versions concurrently for a deprecation window (e.g., 90 days); consumers pin versions; the platform provides backfills. Optionally train new versions with a compatibility loss so old-to-new is approximately aligned, which reduces but does not remove the need for retraining.
2. **Freshness.** Batch daily embeddings plus a streaming session component. SLA per tier: e.g., p99 staleness < 5 minutes for the real-time component, < 24 h for batch. Fallback when missing: cohort embedding by locale/device, never a zero vector silently.
3. **Objectives.** A single embedding trained on one surface's labels underserves the others. Use a multi-task pre-training objective across surfaces, plus per-consumer lightweight heads that consumers own. Platform owns the backbone quality metrics (e.g., cross-surface probing tasks), consumers own their heads.
4. **Governance.** Ads use of organic behaviour may require consent or be restricted by regulation in some markets; sensitive categories must be excluded from ads targeting. Contract encodes allowed uses per consumer, enforced by access control and audited lineage — not a wiki page.
5. **Observability.** Distribution drift monitors per version (norms, mean cosine to previous version, nearest-neighbour overlap), consumer-side canaries.

**Contract design.** An interface spec (dims, dtype, normalisation, version, staleness, allowed uses), SLOs, a deprecation policy, and a change process: breaking changes require consumer sign-off and a migration plan funded by the platform.

**Adoption.** Measure each consumer's lift from adopting (A/B), publish it, and do the first integration for them. Track platform value as the sum of consumer A/B lifts plus avoided duplicated cost.

</details>

**Follow-ups:**

- "Ads wants to fine-tune the backbone on conversions, which hurts search. Who decides?"
- "How would you detect that an embedding update silently hurt a consumer?"

**Red flags:**

- Treats it as a modelling problem only.
- No versioning or governance story.

#### Q24.16 — Explaining ROI to executives
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** "Your CFO asks why the ranking team needs 40% more GPU budget next year. You have five minutes. What do you say, and what do you bring?"

**Listen for:**

- Metric translation from model metrics to business outcomes.
- Honest uncertainty with ranges and assumptions.
- Marginal ROI, not average ROI.
- Alternatives and what happens if denied.
- Brevity and a clear ask.

<details markdown="1">
<summary>Model answer</summary>

**Structure.** First sentence: the ask and the return. "We're asking for Y dollars more in GPU spend, which we expect to return three to five times that in annual revenue, with the main risk being that model gains saturate; we'll know by Q2 and can release half the budget if they do."

**Evidence.** The historical relationship between compute and launched gains: e.g., over the last four quarters, ranking launches delivered +2.4% revenue cumulatively, and the three largest wins were compute-bound (longer user sequences, larger embedding tables, a re-ranking stage). Each was measured by A/B with long-term holdout confirmation. Show marginal returns: the last doubling of model compute produced about +0.8% revenue; we project the next produces +0.4-0.6% — diminishing but still above cost.

$$
\text{Marginal ROI} = \frac{\Delta \text{Rev}}{\Delta \text{Cost}} \approx \frac{0.5\% \times R}{\Delta C}
$$

With R = 2B USD in ads revenue influenced, 0.5% is 10M USD; if the incremental GPU cost is 3M USD, the marginal return is roughly 2.7-4x across the 0.4-0.6% range.

**Alternatives.** (a) Efficiency work — quantisation and distillation — saves about 25% of current serving, which we are already doing and which funds part of the ask; (b) get half the budget, prioritise the highest-return item; (c) deny — revenue gains in next year's plan fall roughly by a third.

**What to bring.** One page: ask, return range, evidence, alternatives, risk and checkpoint. Not a slide on transformer architectures.

</details>

**Follow-ups:**

- "How confident are you in the attribution of revenue to ranking versus seasonality?" — long-term holdouts.
- "The CFO says: 'Other teams claim the same revenue'. How do you handle double counting?"

**Red flags:**

- Talks model metrics to a CFO.
- No ranges, no checkpoint, no alternative.

#### Q24.17 — Build vs buy: the LLM layer
`Level: Staff` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "Your company wants LLM-powered query understanding and relevance labelling for search, and possibly generated summaries. Do you use a commercial LLM API, self-host an open-weight model, or train your own? Walk me through how the decision changes over time."

**Listen for:**

- Separating use cases with different latency, volume and risk profiles.
- Cost per query arithmetic and volume thresholds.
- Data governance and vendor lock-in.
- Distillation as the bridge from API to owned models.
- An evaluation harness owned in-house regardless of choice.

<details markdown="1">
<summary>Model answer</summary>

**Split by use case.**

- *Offline relevance labelling*: latency-insensitive, high value per label, moderate volume (millions/month). Start with the strongest API model; quality is what matters, and batch pricing is cheap relative to human labels.
- *Online query understanding* (rewrite, intent, attribute extraction): billions of queries, p99 budget of tens of ms. API calls at that volume are cost- and latency-prohibitive. Cache head queries offline with a large model; for torso/tail, distil into a small self-hosted model (or a fine-tuned open-weight model of a few billion parameters) serving within budget.
- *Generated summaries*: user-facing, high risk; start with API in a limited launch with grounding and citations; move to self-hosted when volume and evaluation maturity justify it.

**Cost arithmetic.** If a summary costs on the order of 1k input + 200 output tokens and the API price is $p_{in}$ and $p_{out}$ per million tokens, cost per query is $10^{-3} p_{in} + 2\times10^{-4} p_{out}$ dollars. At 100M queries/day even fractions of a cent become tens of millions per year, which is where self-hosting a smaller model on owned GPUs becomes cheaper. Self-hosting has its own fixed cost: an inference team, GPU capacity at peak, and model updates.

**Over time.** Phase 1: API everywhere, vendor-neutral prompt and eval layer, log all inputs/outputs (subject to policy). Phase 2: distil high-volume tasks into owned models using API outputs as labels (check vendor terms). Phase 3: train or continue-pretrain only if domain data is a real moat and the economics justify a team — rarely the case for most companies.

**Non-negotiables.** An in-house evaluation suite (golden sets, LLM-judge calibrated against humans), a router abstraction to switch providers, and data-handling agreements.

</details>

**Follow-ups:**

- "The vendor changes their model and your relevance labels shift. How would you detect and handle that?" — pin versions, eval on golden set.
- "Legal says no user queries may leave our network. Now what?"

**Red flags:**

- One answer for all use cases.
- No cost arithmetic.
- "Train our own foundation model" without economics.

#### Q24.18 — Deprecating a shared model that many teams depend on
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** You own a shared user-embedding model consumed by about twelve downstream teams: ranking, ads, notifications, trust and safety. You have a better successor, but every consumer would need to retrain and re-test. Walk me through how you would retire the old model, or tell me about a time you did something like this.

**Listen for:**

- An inventory of consumers and how each uses the embedding, discovered rather than assumed.
- A dual-serve period with an explicit end date and cost.
- Making migration cheap for consumers: adapters, migration tooling, shared evaluation.
- Sequencing by risk and value, with an early adopter as proof.
- Handling the long tail and the team that will not move.

<details markdown="1">
<summary>Model answer</summary>

Platform deprecations fail for social reasons far more than technical ones. Every consumer sees a cost now and a benefit later, and the owner of the old system usually underestimates how many hidden consumers exist.

**Step 1: Find every consumer.** The registry says twelve; access logs usually reveal more: a notebook-driven weekly job, an analytics dashboard, a forgotten clustering pipeline. A strong candidate audits read access on the embedding store and feature tables for 90 days before announcing anything.

**Step 2: Make the case per consumer.** Each team cares about its own metric. Run the successor through each consumer's offline evaluation where possible, or at minimum report retrieval recall and nearest-neighbour stability on their item sets. "The new model improves ads pCTR AUC by 0.004 in our replay of your training data" is persuasive; "the new model is better" is not.

**Step 3: Make migration cheap.** Options, roughly in order of preference:

- **Do it for them** for the two or three largest consumers, pairing with their engineers. Expensive but it creates proof and goodwill.
- **Provide a linear adapter** that maps new embeddings into the old space, fitted by least squares on overlapping users. It lets consumers switch infrastructure without retraining, buying time; quality is usually slightly below native retraining, so it is a bridge, not a destination.
- **Migration kit**: a shared notebook that retrains a consumer's model with the new feature and produces a standard comparison report.

**Step 4: Dual-serve with a budget and a date.** Serving both models costs real compute and on-call attention. Put a number on it ("dual-serving costs about 15 percent of our team's GPU budget and one on-call page per week") and a date, agreed with consumers' managers in advance. Publish a burndown of consumers migrated.

**Step 5: Sequence.** First an enthusiastic, high-visibility consumer for proof. Then the biggest revenue consumers, where you invest your own engineers. Then the long tail with tooling. Trust and safety goes last if it has regulatory validation requirements, with its own timeline.

**Step 6: The holdout team.** One team will refuse, usually for a legitimate reason such as a frozen launch. Options: extend their date with explicit sign-off from their director, transfer ownership of the old model to them, or freeze the old model with no support and say so in writing. What you must not do is keep it running indefinitely for one team at your cost without a decision recorded.

**What makes this Staff-level.** The candidate treats deprecation as a product launch with customers, a plan, and a cost, and designs the next version so the following deprecation is cheaper: versioned embedding spaces, a consumer registry with contact owners, and a standard evaluation harness consumers run on every upgrade. The thing nobody tells you is that the first successful migration is the most important output, because every later team asks "who else has done it?".

</details>

**Follow-ups:**

- How would you fit and validate the linear adapter, and when would it be unacceptable?
- A director says their team has no capacity this half. What do you do?
- How do you prevent the successor from becoming the next undeprecatable model?

**Red flags:**

- An announcement email and a shutdown date as the whole plan.
- No awareness of hidden consumers.
- Treats consumer reluctance as obstinacy rather than a rational cost.

#### Q24.19 — Raising experimentation standards across an organisation
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** You notice that across your organisation's ranking teams, roughly a third of launched wins fail to reproduce in long-term holdouts. Teams peek at results, pick the best of several metrics, and ship on borderline significance. You do not manage any of these teams. What do you do?

**Listen for:**

- A diagnosis with data before a prescription: how many launches, how much claimed versus realised lift.
- Understanding of the statistics: peeking inflates false positives, multiple metrics inflate them further, winners are biased upward.
- Changes to tooling and defaults rather than exhortation.
- Incentive awareness: teams are rewarded for claimed wins.
- A plan that keeps experiment velocity high.

<details markdown="1">
<summary>Model answer</summary>

This is a classic Staff problem: a real cost spread thinly across many teams, no single owner, and incentives that reward the behaviour.

**1. Quantify the gap.** Before proposing anything, compute the sum of claimed lifts from the past year's launches and compare with the measured cumulative effect from a long-term global holdout, if one exists. A common finding is that realised impact is 30 to 60 percent of claimed. Some shrinkage is expected and not misconduct: if you ship only the experiments whose estimates cleared a threshold, the shipped estimates are biased upward even with perfect practice (the winner's curse). The point is to separate that unavoidable shrinkage from avoidable inflation.

**2. Explain the mechanisms in numbers.** Leaders respond to a concrete example:

- Peeking daily for 14 days and stopping at the first $p<0.05$ can raise the false positive rate from 5 percent to roughly 20 percent or more, depending on how often you look.
- Choosing the best of 5 roughly independent metrics at $\alpha=0.05$ gives a family-wise false positive rate of $1-0.95^5 \approx 23$ percent.
- If the prior probability that a ranking change truly helps is around 20 percent and power is 50 percent, then among significant results about $0.2 \times 0.5 = 0.10$ are true and $0.8 \times 0.05 = 0.04$ are false, so roughly 30 percent of "wins" are false even with no peeking at all.

That last calculation is the most persuasive slide, because it shows the problem is partly structural and teams are not being accused of bad faith.

**3. Change defaults, not people.** Exhortation fails. Tooling succeeds:

- Pre-registration in the experiment platform: one primary metric and guardrails declared at launch; the readout highlights the primary metric and labels the rest exploratory.
- Sequential testing (always-valid confidence sequences or group-sequential boundaries) so peeking is safe by construction.
- Variance reduction with CUPED so teams need less traffic and feel less pressure to cut corners.
- Shrunken effect estimates in readouts, using an empirical Bayes prior fitted to the org's past experiments, so the number on the launch slide is closer to the realised one.
- A standing long-term holdout, so the realised total is visible every quarter.

**4. Fix incentives.** Work with directors so team goals are measured against the holdout or against shrunk estimates, not summed claims. This is the hardest and most important step, and requires a sponsor at director or VP level; the Staff engineer's job is to bring them the analysis and a low-friction plan.

**5. Protect velocity.** Pair stricter standards with faster experiments: CUPED, interleaving for ranking changes where appropriate, and better power calculators. Otherwise teams will route around the platform.

**Outcome framing.** A strong candidate commits to a measurable target: "within two quarters, realised-to-claimed ratio above 70 percent, with experiment count flat or up". See [./01_probability_statistics_and_experimentation.md](./01_probability_statistics_and_experimentation.md) and [./30_causal_inference_beyond_ab_tests.md](./30_causal_inference_beyond_ab_tests.md).

</details>

**Follow-ups:**

- A team lead says sequential testing makes their tests take longer. Respond.
- How would you fit the empirical Bayes prior, and what can go wrong?
- How do you handle a team whose quarterly goal depends on an inflated number already reported?

**Red flags:**

- Proposes a review board that must approve every launch, killing velocity.
- Attributes the gap entirely to dishonesty.
- Cannot explain why peeking inflates false positives.

### Principal

#### Q24.20 — Whether to bet on generative retrieval
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** "Your research team proposes moving product search and recommendation retrieval to generative retrieval — a sequence model that decodes semantic item IDs — and asks for 15 engineers for two years. You're the Principal who must recommend yes or no to the VP. How do you think about it, and what do you recommend?"

**Listen for:**

- Technical understanding of where generative retrieval wins and struggles (cold start, corpus churn, scaling to large corpora, latency of beam search).
- Converting a binary bet into staged options with kill criteria.
- Opportunity cost: what else 15 engineers could do.
- Organisational sequencing with existing retrieval platform.
- A clear recommendation, not "it depends".

<details markdown="1">
<summary>Model answer</summary>

**Technical diagnosis.** Generative retrieval replaces an index with model parameters: items get semantic IDs (e.g., residual-quantised codes from content embeddings), and a seq2seq or decoder model generates IDs given a query or user history, using constrained beam search over a prefix trie of valid IDs.

Potential wins: captures fine-grained query-item interactions beyond a dot product; unifies retrieval with sequence modelling of user histories; semantic IDs share statistical strength across similar items, helping long-tail items with content but little interaction history; can be combined with LLM reasoning over the query.

Known weaknesses: corpus churn — new items require ID assignment and model knowledge of them, so freshness lags compared with an ANN index that only needs an embedding; scaling to hundreds of millions of items has been harder than in published academic benchmarks; beam search with large beams is costly at high QPS; evaluation on public benchmarks often uses small corpora; ID collisions and codebook drift when re-quantising.

**Staged plan instead of a two-year commitment.**

- *Stage 0 (8 weeks, 3 engineers):* offline study on one vertical with 5-10M items. Compare against our tuned dense retriever at matched latency: recall@100, recall on tail items, cold-start items (< 7 days old). Kill if recall at matched latency is more than ~2% worse overall *and* there is no tail win.
- *Stage 1 (1-2 quarters, 6 engineers):* generative retrieval as an *additional candidate source* in production for that vertical, merged upstream of ranking. This is a two-way door: removing a source is a config change. Measure incremental unique candidates that the ranker selects and the A/B lift. Kill if incremental lift < threshold or serving cost per query exceeds budget.
- *Stage 2:* expand to more verticals; invest in incremental ID assignment for fresh items. Consider replacement only if it dominates on quality *and* cost, which may never happen — and that is fine.

**Opportunity cost.** 15 engineers for two years on the shared embedding platform or on LLM-based relevance labelling has more predictable return. The staged plan uses 3, then 6.

**Recommendation.** "Yes to a staged bet, no to a two-year 15-person commitment." Put the decision criteria and the timeline in the memo and pre-commit with the VP and research lead that the kill criteria will be honoured. Make sure the research team's success is defined as *learning fast*, so killing at stage 0 is not career-damaging.

**Principal-level addition.** Align with the retrieval platform roadmap: the platform's multi-source candidate interface should accept generative sources by design, so the bet does not require a separate serving stack. And name the strategic reason to do it at all: if the company believes in unified LLM-based discovery in five years, generative retrieval is option value on that future; the staged bet buys the option cheaply.

</details>

**Follow-ups:**

- "Stage 0 shows +4% on tail items but −1.5% overall. What do you do?" — expect hybrid source use, not binary.
- "The research lead says staging will kill morale and they'll leave. How do you respond?"
- "How do you set the threshold numbers in advance without anchoring on wishful thinking?"

**Red flags:**

- Pure enthusiasm or pure dismissal.
- "It depends" without a recommendation.
- No awareness of cold start and churn.

#### Q24.21 — Consolidating three ranking stacks
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** "Search, feed and ads each built their own ranking stack over eight years: different feature systems, training frameworks and serving. Leadership asks you whether to consolidate. What is your recommendation and how would you run it?"

**Listen for:**

- Distinguishing what should be shared (infra, features, embeddings) from what should not (objectives, model ownership).
- Quantified case: cost, velocity, incident data.
- Migration economics and sequencing; avoiding a big-bang rewrite.
- Organisational design: platform team charter, incentives, decision rights.
- Failure modes of past consolidations.

<details markdown="1">
<summary>Model answer</summary>

**Principle.** Consolidate the layers where the problems are the same and differentiation is low — feature storage and logging, training orchestration, embedding and ANN services, model serving runtime, experimentation. Do not consolidate the layers where the business problems differ — objectives, auction coupling, ranking policies, product rules. The anti-pattern is a single "one model for everything" mandate.

**Case.** Build it with numbers: infra cost by stack, engineers spent on undifferentiated maintenance (often 30-40% in each stack), incident classes (training-serving skew, feature outages), time to port an idea from one surface to another (often quarters). The strongest argument is usually *transfer*: a winning idea in feed ranking (say, longer user sequences) takes 6 months to reach ads because the stacks differ.

**Plan.**

1. *Define the target architecture* as interfaces: feature definitions, a candidate-generation API, a ranking-model serving API, logging schema.
2. *Pick the first layer with the best value/risk ratio* — usually feature logging and the feature store, because it fixes skew everywhere and every later migration depends on it.
3. *Strangler pattern*: new features and models go to the shared stack; old ones migrate opportunistically; deprecate stacks only when usage is near zero.
4. *Ads goes last* in serving because of revenue risk and auction coupling, but first in feature logging because ads suffers the most from skew.
5. *Org:* a platform team with a charter, funded partly from consumer orgs, measured on consumer outcomes; each consumer org keeps modelling teams and objectives. A cross-org architecture council with decision rights over interfaces.

**Failure modes to pre-empt.** The platform becomes the lowest common denominator; consumers fork; the migration has no end date; the platform team optimises for its own roadmap. Countermeasures: consumer SLOs, escape hatches with expiry, and executive-level tracking of migration completion.

**Recommendation.** Consolidate infrastructure in three years with layer-by-layer milestones that each pay back; never consolidate objectives. Expected outcome: 20-30% lower infra cost, idea transfer across surfaces in weeks, fewer skew incidents.

</details>

**Follow-ups:**

- "The ads VP refuses because last year's migration caused an outage. What do you do?"
- "What would make you recommend *against* consolidation?" — e.g., if stacks are about to be replaced by a different paradigm, or if teams are on different business trajectories (divestiture).
- "How do you measure success at 18 months?"

**Red flags:**

- Big-bang rewrite.
- Consolidating objectives or models by mandate.
- No org design.

#### Q24.22 — Responsible AI in ranking and ads
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "An external audit finds that your ads delivery for job and housing ads skews heavily by gender and age, even though advertisers did not target on those attributes. You are the senior technical leader. What happened, what do you do in the next 30 days, and what do you change for the long term?"

**Listen for:**

- Mechanism: optimisation for predicted engagement with correlated features produces skewed delivery even without explicit targeting; auction competition also contributes.
- Immediate mitigation with clear ownership and legal/policy partnership.
- Measurement framework: defining and monitoring disparity metrics.
- Trade-offs between fairness definitions and business metrics, stated honestly.
- Institutional change: launch gates, accountability.

<details markdown="1">
<summary>Model answer</summary>

**Mechanism.** Delivery is driven by bid × pCTR (or pCVR) in an auction. Even if the advertiser targets broadly, the model predicts different engagement rates for different demographic groups through correlated features (interests, browsing history, device). Competition matters too: some demographics are more expensive because other advertisers bid more for them, so a budget-constrained advertiser's impressions drift toward cheaper audiences. The result is skewed exposure for opportunity-related ads — a legal issue in regulated categories in many jurisdictions, and an ethical one everywhere.

**30 days.**

- Treat as a high-severity incident with legal and policy partners; name an owner.
- Measure: for the regulated categories, compute delivery share by group versus the eligible audience share, using privacy-preserving estimation where group attributes are not stored (e.g., aggregate inference via approved methods).
- Mitigate: for regulated categories, remove features that act as close proxies from the delivery models; apply a variance-reduction or re-balancing step in delivery so exposure across groups tracks the eligible audience within a tolerance; restrict targeting options for those categories.
- Communicate: honest disclosure to regulators/auditors as directed by legal; advertiser comms.

**Long term.**

- *Launch gates:* every ranking or delivery model change in regulated categories is evaluated for exposure disparity alongside revenue; a regression blocks launch.
- *Fairness definition chosen explicitly:* exposure parity relative to eligible audience is not the same as equal CTR or equal calibration; they conflict in general (calibration within groups and balance of error rates cannot all hold when base rates differ). Document the chosen definition and why.
- *Cost transparency:* re-balancing has a revenue cost; quantify it and get it accepted at executive level so it is not silently eroded by future optimisation.
- *Ownership:* a responsible-AI function with technical staff embedded in ranking, not a review committee at the end.

**Principal-level framing.** The lesson is that "we didn't use the attribute" is not a defence; optimisation finds proxies. The system needs outcome monitoring, not input auditing.

</details>

**Follow-ups:**

- "The re-balancing costs 1.2% of revenue in these categories. The ads VP wants to reduce it. How do you respond?"
- "How do you measure demographic disparity if you don't collect demographics?"
- "How does this generalise to organic recommendation and creator exposure?"

**Red flags:**

- "We don't use gender, so we're fine."
- Ethics treated as PR or as purely a legal matter.
- No measurement framework.

#### Q24.23 — A bet you got wrong
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "Tell me about the largest technical bet you championed that failed or was cancelled. What did you believe, what was the evidence, when should you have known, and what did the organisation learn?"

**Listen for:**

- A genuinely large bet with organisational cost.
- Clear statement of the beliefs and evidence at decision time.
- Honest analysis of when signals appeared and why they were missed.
- Ownership without self-flagellation.
- Changes to the decision process, not just the specific conclusion.

<details markdown="1">
<summary>Model answer</summary>

**Anatomy.** The belief, the evidence and its quality, the cost committed, the first disconfirming signal and why it was discounted, how the bet ended (ideally by the candidate's own call), the salvage value, and the process change.

**Example narrative.** "I championed replacing our multi-stage ads ranking with a single large model that would score all candidates end to end, trained on a much richer feature set, served on GPUs. I believed the multi-stage funnel was losing value because early stages were too weak, and an offline study showed +3% revenue-weighted AUC from the single model on a sample of candidates.

"We committed 12 engineers for three quarters. The first disconfirming signal was at month two: the serving cost estimate for scoring 5,000 candidates per request was 4x the plan because of feature fetching, not model compute. I discounted it because I believed we could cache features. At month five the online test showed +0.8% revenue, not the 3% projected — most of the offline gain came from candidates the old pre-ranker already passed through, so the funnel wasn't losing as much as I thought. My offline study had measured the wrong counterfactual: I scored candidates sampled from the final stage, not from the full candidate set.

"I recommended stopping at month six. Salvage: the richer features moved into the existing final-stage ranker and delivered +0.6% on their own at a tenth of the cost. Process changes I drove: offline studies for funnel changes must evaluate on the full candidate distribution with a funnel-loss analysis (how much final-stage value is blocked by early stages), and every bet over five engineers has a pre-registered month-two cost checkpoint with a kill threshold.

"When should I have known? At month two. My mistake was treating cost risk as solvable engineering rather than as evidence about the bet's value."

</details>

**Follow-ups:**

- "How did the engineers on that project fare afterwards?" — expect concern for their careers and recognition.
- "What bet are you currently making that might fail in the same way?"

**Red flags:**

- The failure is someone else's fault or "external factors".
- The bet is trivially small.
- No process change.

#### Q24.24 — Allocating a constrained accelerator budget across teams
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Next year your organisation gets a fixed accelerator budget: roughly 4,000 GPU-equivalents. Requests from search, recommendations, ads, and a new LLM assistant team sum to 7,000. Leadership asks you to recommend an allocation and a process. What do you propose?

**Listen for:**

- Separating serving (committed, revenue-bearing) from training and exploration (elastic).
- A common currency: marginal business value per GPU, with honest uncertainty.
- Efficiency as a source of supply, not just allocation of demand.
- A reserved exploration pool for bets that cannot yet show ROI.
- A process with quarterly review, not a one-time negotiation.

<details markdown="1">
<summary>Model answer</summary>

The trap is to treat this as a negotiation among teams. A Principal reframes it as a portfolio decision with a common currency, and also asks where more supply can come from.

**1. Decompose demand.** Ask each team to split its request into:

- **Serving at current traffic**: non-negotiable, since it carries revenue. Typically the largest and most predictable chunk.
- **Serving growth**: traffic growth and planned model-size increases.
- **Production training**: scheduled retrains.
- **Experimentation and research**: elastic and the most compressible.

Suppose serving at current traffic totals 2,200. That leaves 1,800 to allocate among 4,800 of other demand. Already the conversation is narrower.

**2. Find supply before cutting demand.** A Principal knows serving efficiency is often the cheapest GPU source. Ask each team for its utilisation numbers. Typical levers: INT8 or FP8 quantisation (often 1.5 to 2x throughput for ranking models with negligible quality loss), better batching, distilling the heaviest ranking stages, and cutting candidate depth where marginal gain is flat. Recovering 20 percent of serving yields about 440 GPUs. Commit to this as a funded efficiency program, not a hope, because teams rarely prioritise it unprompted. See [./20_efficient_inference_and_serving.md](./20_efficient_inference_and_serving.md).

**3. A common currency for the rest.** For each increment, ask: "What do the next 100 GPUs buy?" Mature teams can answer from scaling curves: ads ranking might show that doubling model compute has historically produced about 1 percent revenue lift, which at the company's scale is a large number. Search might show relevance gains with a weaker revenue link. The LLM assistant cannot show ROI yet. Do not force a fake number on it; treat it as an option, not an investment with known return.

**4. Portfolio structure.** A defensible shape:

- Fund serving fully, net of committed efficiency savings.
- Allocate production training and serving growth by marginal value per GPU, with ads and recommendations likely ahead because their value curves are measured.
- Reserve a fixed exploration pool, say 10 to 15 percent, for bets like the assistant, with explicit milestones that would graduate it to the value-based pool or shut it down.
- Keep a small unallocated buffer for incidents and launches.

**5. Process, not a number.** Quarterly reallocation based on measured utilisation and realised value; a preemptible shared pool so idle training capacity is used by research; and chargeback or showback so teams see their own costs. Without showback, every team inflates requests the following year.

**6. Communicate the trade-off honestly.** The recommendation to leadership should state what is not funded and what it costs: "Search ranking's proposed 3x model is deferred two quarters; we estimate this delays about 0.3 percent search quality lift." Leaders can only make a real decision if the cost of the decision is visible.

**What separates Principal from Staff.** A Staff engineer optimises their own team's request. A Principal creates the currency and the process, finds supply the teams were not looking for, and protects a small amount of capacity for bets the value model cannot yet see.

</details>

**Follow-ups:**

- The assistant team's VP escalates, saying the exploration pool is too small. How do you respond?
- How would you estimate marginal value per GPU for search, where revenue attribution is weak?
- What changes if the budget is cloud spend instead of owned hardware?

**Red flags:**

- Proportional cuts across all teams.
- No distinction between serving and training.
- Ignoring efficiency as a source of capacity.
- Demanding precise ROI from an exploratory bet.

#### Q24.25 — Redrawing team boundaries to match the architecture
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your organisation has separate teams for retrieval, ranking, and the feed UI, plus a central ML platform team. Ranking keeps shipping offline wins that do not show up online because retrieval and ranking optimise different objectives, and every cross-stage change needs three teams' roadmaps to align. The VP asks whether to reorganise and how. What do you recommend?

**Listen for:**

- Conway's law applied deliberately: team boundaries should sit where interfaces are stable.
- Diagnosis of which interfaces are actually stable and which are churning.
- Alternatives to a reorganisation: shared objectives, joint ownership of the interface, an embedded virtual team.
- Costs of reorganising: lost context, morale, months of reduced output.
- A transition plan and a measure of success.

<details markdown="1">
<summary>Model answer</summary>

A Principal treats team structure as part of the architecture. The symptom here, offline wins that do not translate online and cross-stage changes that stall, is the classic sign that a team boundary sits across an interface that is still evolving.

**1. Diagnose before prescribing.** Look at the last year's launches. How many required changes in more than one stage? How long did those take relative to single-stage launches? Where did offline-online gaps arise? A typical finding: single-stage changes ship in about four weeks, cross-stage changes take three to four months, and a growing share of the remaining headroom is cross-stage (for example, retrieval needs to know what ranking values, and ranking's gains are capped by what retrieval returns). If the diagnosis instead shows most headroom within stages, do not reorganise.

**2. Apply the stability test.** Team boundaries work when the interface between them is stable and narrow. The feed UI to ranking interface (a ranked list with metadata) is usually stable. The retrieval to ranking interface is not: candidate count, the objective retrieval optimises, and shared features change together. The platform team's interface (feature store, training infrastructure, serving) is stable in principle but often leaks when the platform lacks a product owner.

**3. Consider options in order of disruption.**

- **Shared objective and joint metric.** Give retrieval and ranking one north-star metric and a joint offline evaluation that measures end-to-end quality, such as recall of ranker-preferred items at the candidate cutoff. Cheap, and sometimes enough.
- **Interface ownership.** Assign one Staff engineer to own the retrieval-ranking contract with authority over both roadmaps for that scope.
- **Virtual team.** A standing cross-stage squad with engineers from both teams for a specific multi-quarter goal.
- **Reorganise by surface.** Merge retrieval and ranking into a single relevance team per surface (home feed, search), with the platform team providing shared infrastructure. This aligns ownership with the objective, at the cost of some duplicated retrieval expertise across surfaces.

**4. Recommend and price it.** A strong recommendation might be: start with the joint metric and interface owner immediately, and if cross-stage lead time does not halve within two quarters, reorganise by surface. Be explicit about costs: a reorg typically costs a quarter of reduced output, risks losing people whose roles change, and breaks tacit knowledge. Name who would lead each new team and how the on-call and model ownership move.

**5. Protect what works.** Keep retrieval infrastructure (ANN indexes, embedding training pipelines) as a shared platform even if modelling moves to surface teams; otherwise each surface rebuilds it. See [./04_retrieval_system_architecture.md](./04_retrieval_system_architecture.md) and [./14_recommender_systems_end_to_end.md](./14_recommender_systems_end_to_end.md).

**6. Define success.** Cross-stage launch lead time, the ratio of online to offline gains, and engineer retention through the transition.

**What makes this Principal.** The candidate connects architecture, objectives, and organisation as one design problem, and offers a staged path where the cheapest intervention is tried first with a pre-agreed trigger for the expensive one. The thing nobody tells you is that reorganisations solve the last problem; design the new boundaries around where you expect the interfaces to churn next, not where they churned last year.

</details>

**Follow-ups:**

- How would you measure whether the joint metric is working after one quarter?
- Which engineers do you most worry about losing, and how do you keep them?
- What would make you recommend the opposite: splitting a merged team?

**Red flags:**

- Recommends a reorganisation immediately without diagnosis.
- Ignores the human cost of reorganising.
- Treats the problem as purely technical (a better loss function) or purely organisational.

## Case study / design exercise

**Prompt.** You join as the Principal engineer for a company's discovery organisation (search, home feed, and sponsored placements across both). It is 40 minutes before your first staff meeting with the VP. You have this information:

- Three separate ranking stacks; ML infra spend is 60M USD per year, growing 35% annually.
- Organic engagement is flat for three quarters; ads revenue grows 12% but advertiser complaints about CPA volatility are rising.
- The research team is pushing generative retrieval and an LLM answer module; a competitor launched conversational shopping six months ago.
- Last year: 14 SEV-2+ incidents in ML systems, 8 caused by feature pipeline issues.
- Leadership wants a three-year technical strategy within a month, and a 15% cost reduction this year.

Produce the outline of the strategy you will present, including the first 90 days, the main bets and their kill criteria, and what you will say no to.

**Expected phases.**

1. *Clarify and diagnose (5-8 min):* what data exists, what's known about incident and cost drivers, what the VP's actual goals are, and what decisions have already been made.
2. *Diagnosis statement (5 min):* a sharp, numerical diagnosis — e.g., "we are paying three times for undifferentiated infrastructure, our data reliability is the top incident cause, and our ability to measure long-term effects is weak, which makes every bet a guess".
3. *Guiding policy (5 min):* 3-5 principles.
4. *Sequenced actions and bets (15 min):* year-by-year, with cost-saving items early to meet the 15% target and fund later bets.
5. *Saying no and risks (5 min):* explicit non-goals and the top risks with mitigations.
6. *Communication (5 min):* how this is presented to the VP, peers, and teams.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Diagnosis | Identifies cost, reliability and measurement issues | Connects them causally and quantifies; finds the single leverage point |
| Strategy | Reasonable roadmap with phases | Guiding principles that resolve future disputes; non-goals explicit |
| Bets | Mentions GR and LLMs with some staging | Staged options with kill criteria and opportunity cost; ties to platform interfaces |
| Cost | Identifies savings areas | Credible 15% plan this year without stalling bets; marginal ROI framing |
| Org and influence | Identifies stakeholders | Decision rights, funding model, adoption plan, comms per audience |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Diagnosis.** (1) Duplication: three stacks share most infra needs; estimate 30-40% of ML infra and maintenance effort is duplicated. (2) Reliability: feature pipelines cause most incidents and likely also cause silent quality losses (skew), which may partly explain flat engagement. (3) Measurement: no long-term holdouts, so the organisation cannot tell if launches hurt long-term engagement; advertiser CPA volatility suggests calibration issues and pacing interactions. (4) Competitive pressure is real but under-specified.

**Guiding policy.** Share infrastructure, not objectives. Reliability and measurement before ambition. Every bet is staged with pre-registered kill criteria. Buy commodity, build where our data is the moat. Each half ships something that pays for itself.

**First 90 days.** Instrument cost per surface per stage; set up long-term holdouts on each surface; ship per-segment calibration monitors for ads; convene an architecture council with leads from each stack; agree interface specs for features and candidate generation.

**Cost (this year, 15%).** Quantise and distil the largest serving models (int8 typically 20-40% serving savings with negligible quality loss after validation); right-size retraining frequency per model using freshness-decay curves; deduplicate embedding computation across surfaces; move offline labelling and evaluation jobs to spot/preemptible capacity. Each item measured.

**Year 1.** Unified feature logging and store (fixes the incident class), shared embedding/ANN service, experiment platform upgrades (CUPED, interleaving, long-term holdouts). Ads: unify calibration and pacing feedback loops to address CPA volatility.

**Year 2.** Consolidated ranking serving runtime and training orchestration; shared user representation with surface heads; organic and ads blending on a calibrated value scale.

**Bets.** LLM for query understanding and relevance labelling (high confidence, modest cost — do now). LLM answer/conversational module: bounded launch on specific query classes, API-based, with grounding and a factuality guardrail; kill if engagement and satisfaction gains are not above serving cost after two quarters. Generative retrieval: staged as in Q24.20, as an additional candidate source; 3 engineers for stage 0.

**Say no to.** A fourth ranking stack for conversational search; a full rewrite of ads serving in year 1; training a proprietary foundation model.

**Comms.** VP: one-page memo with the ask, the money and checkpoints. Peers: joint design docs and the architecture council. Teams: what changes for them this quarter and how their work maps to the strategy.

</details>

## Rapid-fire round

1. What is the single most important counterfactual question in a behavioral interview?
2. Name the four common Staff archetypes.
3. What three parts does a good technical strategy have?
4. One-way door or two-way door: changing the logging schema?
5. What is the most underestimated term in build-vs-buy TCO?
6. Why does a launch check based only on AUC miss calibration incidents?
7. In an incident, what comes before diagnosis?
8. What is the "strangler" migration pattern?
9. What does "disagree and commit" require on both sides?
10. Why should killing a research idea be celebrated?
11. What should the first sentence of an exec memo contain?
12. Why is "we didn't use the protected attribute" not a sufficient fairness defence?
13. What is a staged bet, and why does it change the decision?
14. Give one strong signal that a candidate's "we" hides a lack of personal contribution.

<details markdown="1">
<summary>Answers</summary>

1. "If you had not been there, what would have happened?" — it separates contribution from proximity.
2. Tech lead, architect, solver, right hand.
3. Diagnosis, guiding policy, coherent actions (plus, for ML platforms, metrics, bets with kill criteria and non-goals).
4. One-way door, effectively: historical data and every downstream consumer depend on it; changes are expensive to reverse.
5. Exit cost (and, close behind, ongoing people cost).
6. AUC is invariant to monotone transformations of the score, so a uniformly or within-segment miscalibrated model can have unchanged AUC while auction outcomes change dramatically.
7. Mitigation: rollback, kill switch or fallback.
8. Route new work to the new system while incrementally migrating old functionality, retiring the old system only when usage approaches zero.
9. The disagreement was voiced with evidence before the decision, and afterwards the commitment is wholehearted, including not undermining or relitigating it.
10. Cheap, early kills free capacity for better bets; punishing kills makes people hide bad news and over-invest in failing projects.
11. The decision requested and the recommendation, with the key number.
12. Optimisation finds proxies in correlated features, and auction dynamics alone can skew delivery; only outcome measurement reveals disparity.
13. Breaking a large irreversible commitment into small reversible stages with kill criteria; it converts the decision into buying an option cheaply, which raises expected value and lowers risk.
14. They cannot name a specific decision they made that someone else might have made differently, or cannot describe alternatives they personally rejected.

</details>

## Preparation notes for candidates

- **Build a story bank of 8-10 stories**, each mapped to multiple themes (ambiguity, disagreement, failure, influence, mentoring, incident, strategy, saying no). For each, write down: the decision, two real alternatives, the evidence at the time, who disagreed, numbers, counterfactual, and what you'd do differently. If you can't fill a field, the story is weaker than you think.
- **Rehearse being interrupted.** Good interviewers will not let you finish your narrative; they will jump to "why not option B?". Practise answering probes, not telling stories.
- **Quantify everything you honestly can**, and say when you can't. Ranges are fine; vagueness is not.
- **Own failures cleanly.** The failure story is where Principal candidates are most often separated from Staff ones: the depth of the process change you drove afterwards is the signal.
- **Know your scope.** Be precise about teams, systems and decision rights. Inflation is detected within two follow-ups and destroys credibility for the rest of the loop.
- **Have a point of view on the field's live bets**: generative retrieval, LLMs in ranking and labelling, build-vs-buy for vector search, long-term value optimisation. Principal candidates are expected to hold reasoned, falsifiable opinions.
- **Common traps:** stories where nobody disagreed; "we" with no "I"; outcomes described as feelings; regrets that are disguised boasts ("I worked too hard").

## Further reading

- Rumelt, 2011, *Good Strategy Bad Strategy* — the diagnosis / guiding policy / coherent action structure used throughout this chapter.
- Larson, 2021, *Staff Engineer: Leadership Beyond the Management Track* — the archetypes and the shape of Staff+ work.
- Reilly, 2022, *The Staff Engineer's Path* — practical guidance on scope, influence and project leadership.
- Fournier, 2017, *The Manager's Path* — useful for understanding the management partner's perspective and the IC/manager boundary.
- Kohavi, Tang and Xu, 2020, *Trustworthy Online Controlled Experiments* — the experimentation culture that makes technical strategy measurable.
- Sculley et al., 2015, *Hidden Technical Debt in Machine Learning Systems* — the vocabulary for platform and consolidation arguments.
- Beyer et al., 2016, *Site Reliability Engineering* — incident command, postmortems and SLOs.
- Ali et al., 2019, *Discrimination through Optimization: How Facebook's Ad Delivery Can Lead to Biased Outcomes* — the canonical evidence that delivery optimisation alone produces skew.
- Kleinberg, Mullainathan and Raghavan, 2017, *Inherent Trade-Offs in the Fair Determination of Risk Scores* — why fairness definitions conflict.
- Duke, 2018, *Thinking in Bets* — decision quality versus outcome quality, for reasoning about bets under uncertainty.
