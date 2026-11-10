# Slothy Long-Term Memory Forgetting Algorithm

| Field | Value |
| --- | --- |
| **Project** | Slothy — an adaptive personal agent |
| **Repository** | [GitHub · Mzys521/slothy](https://github.com/Mzys521/slothy) |
| **Design date** | 2026-11-10 |
| **Document status** | Preliminary design |
| **Core scope** | Long-term memory management, frequency saturation, weight evaluation, and selective forgetting |

**Language:** English · [中文](Long-Term-Memory-Forgetting-Algorithm-zh-CN)

---

## 1. Overview

### 1.1 Background

In personalized agent systems built on large language models, long-term memory is responsible for persistently recording information such as user preferences, behavioral habits, knowledge background, research interests, and ongoing projects.

Compared with short-term memory, long-term memory has already been extracted, filtered, and compressed, so its overall data volume is relatively small. Even so, it still cannot grow without bound.

Without an effective management mechanism, long-term memory runs into the following problems:

- **Memory redundancy:** similar information keeps accumulating, increasing both storage and retrieval cost.
- **Memory staleness:** user knowledge levels, habits, and preferences change over time, so some historical memories are no longer accurate.
- **Weight imbalance:** information that appears frequently in a short window may disproportionately influence how important a memory is judged to be.
- **Retrieval interference:** an excess of low-value memories can degrade the recall and ranking of relevant memories.

Long-term memories, however, cannot simply be deleted by creation time or access order.

A user's long-standing preference, for example, may be mentioned only rarely yet remain highly valuable, while a short-lived task may appear frequently but lose its value quickly once the task ends.

A forgetting algorithm is therefore needed that can evaluate memory value, suppress the influence of abnormal frequency spikes, and support subsequent dynamic updates.

### 1.2 Design Goals

This preliminary algorithm aims to:

1. Build a quantifiable weight from how often a memory appears.
2. Reduce the impact of short-term high-frequency data on the memory weight distribution.
3. Avoid excessively strong coupling between memories caused by global normalization.
4. Control the rate of weight growth through an adjustable parameter.
5. Provide a mathematical foundation for later work on time decay, memory conflict detection, and dynamic forgetting.

One point must be made explicit: **occurrence frequency only reflects how often a memory has been repeatedly observed; it does not fully represent a memory's importance or its truthfulness.**

The current design therefore treats frequency as a baseline indicator of memory weight, not as the sole criterion for the value of a long-term memory.

## 2. Preliminary Design: Frequency-Based Weight Normalization

### 2.1 Memory Frequency Statistics

One approach is to use the short-term memory extraction mechanism to map behaviors, preferences, and needs from user input into semantic tags.

For example:

if a user repeatedly discusses LangGraph basics, node definitions, and state management, semantic extraction yields the relevant tags, and the occurrence count of each tag can be tracked.

Definitions:

- $m_i$: the $i$-th long-term memory.
- $f_i$: the cumulative effective occurrence frequency of the semantic tag corresponding to memory $m_i$.
- $f_{\min}$: the minimum frequency in the current memory set.
- $f_{\max}$: the maximum frequency in the current memory set.
- $w_i$: the normalized weight of memory $m_i$.
- $\Delta$: the preset forgetting threshold.

The preliminary forgetting condition is defined as:

$$
w_i \leq \Delta
$$

When a memory's weight is at or below the preset threshold, it is marked as a forgetting candidate.

### 2.2 Min-Max Normalization

First, Min-Max normalization maps frequency into the interval $[0,1]$:

$$
w_i=\frac{f_i-f_{\min}}{f_{\max}-f_{\min}}
$$

This requires:

$$
f_{\max} > f_{\min}
$$

When all memories occur with the same frequency, the denominator is zero, so an additional handling strategy must be defined.

This method preserves the relative ordering of frequencies and confines weights to a fixed interval.

Its drawbacks, however, are equally obvious.

## 3. Problem Analysis and Algorithm Refinement

### 3.1 Problem 1: Short-Term High-Frequency Data Causes Weight Imbalance

Min-Max normalization depends on the maximum and minimum values across the entire memory set.

Suppose a short-term task is discussed heavily within a brief period: the occurrence frequency of its corresponding tag rises rapidly and becomes the new maximum $f_{\max}$.

Because the normalization denominator grows accordingly, the relative weights of other long-term memories may fall sharply.

Under a fixed forgetting threshold, some historical memories may therefore be incorrectly marked for deletion.

In other words:

**A change in the frequency of one memory can indirectly alter the weight distribution of the entire memory set.**

To mitigate this, a natural first step is to apply a nonlinear compression to high-frequency data.

### 3.2 Option 1: Logarithmic Frequency Transform

Introduce the natural logarithm:

$$
\operatorname{sat}(f_i)=\ln(f_i)
$$

which requires:

$$
f_i > 0
$$

The logarithm slows the growth of weight as frequency increases; its derivative is:

$$
\frac{d}{df_i}\ln(f_i)=\frac{1}{f_i}
$$

As frequency grows, the marginal increment of the function declines.

Substituting this function into the Min-Max normalization formula yields:

$$
w_i=\frac{\ln(f_i)-\ln(f_{\min})}{\ln(f_{\max})-\ln(f_{\min})}
$$

By the laws of logarithms:

$$
w_i=\frac{\ln\left(\frac{f_i}{f_{\min}}\right)}{\ln\left(\frac{f_{\max}}{f_{\min}}\right)}
$$

Although the logarithmic transform compresses the absolute differences among high-frequency data, two problems remain:

1. After logarithmic compression, the weight differences among some high-frequency memories may become small, which weakens the ability to distinguish those memories by frequency.
2. The normalized result still depends on $f_{\max}$ and $f_{\min}$, so global coupling between memories is not eliminated.

In addition, the natural logarithm has no finite saturation bound, so strictly speaking it is not a bounded saturation function.

Further refinement is therefore required.

### 3.3 Option 2: Square-Root Saturation Function

Consider a square-root form:

$$
\operatorname{sat}(f_i)=\sqrt{\frac{f_i}{f_i+f_{\min}}}
$$

With $f_{\min}>0$ and $f_i\geq0$, this function has the following properties:

- It is monotonically increasing.
- Its output lies in the interval $[0,1)$.
- As frequency grows, it approaches 1.
- Its growth rate declines in the high-frequency region.

The function can therefore compress high-frequency data further.

It still has design shortcomings, though:

**First, it depends on the global minimum frequency.**

$f_{\min}$ changes as the memory set changes, so the degree of compression is influenced by the global data distribution.

**Second, its tuning capability is limited.**

Because $f_{\min}$ participates directly in the computation, the saturation rate cannot be controlled independently.

**Third, it cannot guarantee sufficient separation between high-frequency memories.**

When frequencies are very high, results may still cluster within a narrow range close to 1.

In particular, when $f_{\min}=0$, the function equals 1 for all $f_i>0$, so positive-frequency data can no longer be distinguished at all.

A better approach is therefore to replace $f_{\min}$ with an independent adjustable parameter and to simplify the function structure.

### 3.4 Option 3: Rational Saturation Function

The final choice is the rational saturation function:

$$
\operatorname{sat}(f_i)=\frac{f_i}{f_i+c}
$$

where:

$$
c>0,\qquad f_i\geq0
$$

Here $c$ is the half-saturation constant, which controls how fast the frequency weight grows.

#### 3.4.1 Monotonicity

Taking the first derivative:

$$
\operatorname{sat}'(f_i)=\frac{c}{(f_i+c)^2}
$$

Since $c>0$:

$$
\operatorname{sat}'(f_i)>0
$$

which proves that the function increases monotonically with frequency.

#### 3.4.2 Diminishing Marginal Returns

Taking the second derivative:

$$
\operatorname{sat}''(f_i)=-\frac{2c}{(f_i+c)^3}
$$

Since:

$$
\operatorname{sat}''(f_i)<0
$$

the function exhibits diminishing marginal increments.

That is, as frequency grows, each additional occurrence contributes less to the weight.

#### 3.4.3 Saturation

As frequency tends to infinity:

$$
\lim_{f_i\to\infty}\frac{f_i}{f_i+c}=1
$$

The frequency weight therefore has a fixed upper bound and will not grow indefinitely with frequency.

#### 3.4.4 The Half-Saturation Constant

When $f_i=c$:

$$
\operatorname{sat}(c)=\frac{c}{c+c}=\frac12
$$

So $c$ directly determines the occurrence frequency required for the function to reach a weight of 0.5.

Its effects are:

- **Small $c$:** weights grow quickly, so even low frequencies attain relatively high weight.
- **Large $c$:** weights grow slowly, so the same frequency yields a lower weight.
- **$f_i\gg c$:** the weight approaches 1, and additional frequency has little marginal effect.

Note that increasing $c$ does not necessarily improve separation across all frequency ranges; it changes the growth scale of the entire function.

Compared with the two previous transforms, the rational saturation function's main advantages are independent parameters, a bounded result, simple computation, and a clear mathematical interpretation.

## 4. The Final Algorithm

### 4.1 Removing the Second Normalization

If the saturation function is again substituted into Min-Max normalization:

$$
w_i=\frac{\operatorname{sat}(f_i)-\operatorname{sat}(f_{\min})}{\operatorname{sat}(f_{\max})-\operatorname{sat}(f_{\min})}
$$

then even though the function has been nonlinearly compressed, the final weight still depends on the global maximum and minimum frequencies.

The weight corresponding to the maximum frequency is always exactly 1.

When the frequency of one memory suddenly rises and changes $f_{\max}$, the relative weights of other memories may still shift.

It was therefore decided to drop the additional Min-Max normalization entirely.

### 4.2 Final Frequency Weight Formula

The rational saturation function is used directly as the memory's frequency weight:

$$
w_i^{(\mathrm{freq})}=\operatorname{sat}(f_i)=\frac{f_i}{f_i+c}
$$

Subject to:

$$
c>0,\qquad f_i\geq0
$$

It follows that:

$$
0\leq w_i^{(\mathrm{freq})}<1
$$

This design offers the following advantages:

1. **Independence:** a change in one memory's frequency does not directly change the frequency weights of other memories.
2. **Boundedness:** the weight lies naturally in $[0,1)$, so no further normalization is needed.
3. **Tunability:** the parameter $c$ adjusts the weight growth curve.
4. **Stability:** the marginal contribution of high-frequency data declines.
5. **Computational efficiency:** computing each memory's weight is $O(1)$.

It should be noted that this function compresses only cumulative frequency. It cannot automatically detect short-term abnormal repetition, nor can it distinguish long-term stable high frequency from short-term bursty high frequency.

### 4.3 Forgetting Threshold

The forgetting threshold from the preliminary design is retained:

$$
w_i^{(\mathrm{freq})}\leq\Delta
$$

where:

$$
0\leq\Delta<1
$$

When the weight falls below the threshold, the memory is marked as a forgetting candidate.

Physical deletion is not recommended at this point.

Low frequency does not necessarily mean low value. Some key preferences, important constraints, or information explicitly specified by the user may need to be retained long-term even if they occur only once.

The current forgetting threshold is therefore better suited as a candidate screening condition; actual deletion requires additional evidence.

### 4.4 Parameter Example

Assume:

$$
c=10
$$

The weights corresponding to different occurrence frequencies are:

| Occurrence frequency $f_i$ | Weight $w_i$ |
| -------------------------- | ------------ |
| 1                          | 0.0909       |
| 5                          | 0.3333       |
| 10                         | 0.5000       |
| 20                         | 0.6667       |
| 50                         | 0.8333       |
| 100                        | 0.9091       |
| 1000                       | 0.9901       |

These data show that:

when frequency rises from 1 to 10, the weight changes markedly; once frequency has reached a high level, further increases produce progressively smaller weight gains.

This property dampens the unbounded amplification effect of repeated occurrences.

## 5. Future Extension: Time Decay

### 5.1 Background

Managing long-term memory by occurrence frequency alone has another important flaw:

**the user's own state changes over time.**

For example:

at some stage the user is learning LangGraph, and the agent extracts the following memory from the conversation:

> The user is a LangGraph beginner and needs fundamental concepts and entry-level code examples.

After several months of study, the user can independently develop LangGraph projects.

At this point, the original "LangGraph beginner" memory is no longer accurate.

Even if that memory had a high historical frequency, it should no longer serve as valid evidence for the current user profile.

The time dimension therefore needs to be introduced into the memory weight model.

### 5.2 Time Decay Function

One preliminary idea is to build the weight from both frequency and time:

$$
w_i=\alpha\operatorname{sat}(f_i)+\beta T(\Delta t_i)
$$

where:

- $\alpha$: frequency weight coefficient.
- $\beta$: time weight coefficient.
- $\Delta t_i$: time elapsed since the memory was last effectively confirmed.
- $T(\Delta t_i)$: time decay function.

Note that a positive term $\beta\Delta t_i$ cannot simply be used as the decay term, because with $\beta>0$ that term grows as time passes.

An exponential decay function can be used instead:

$$
T(\Delta t_i)=e^{-\lambda\Delta t_i}
$$

where:

$$
\lambda>0,\qquad\Delta t_i\geq0
$$

and $\lambda$ is the time decay rate.

Under this candidate model:

$$
w_i=\alpha\frac{f_i}{f_i+c}+\beta e^{-\lambda\Delta t_i}
$$

One can further set:

$$
\alpha+\beta=1,\qquad\alpha,\beta\geq0
$$

so that the combined weight stays within $[0,1]$.

### 5.3 Limitations of Time Decay

Time decay can only express a time score that gradually decreases as a memory ages; it cannot directly identify whether a memory has become invalid.

For example:

- The user has grown from a LangGraph beginner into an experienced developer.
- The user explicitly states that they no longer use a certain technology.
- The user's long-term preferences have changed.
- A project has ended.

These situations involve changes in memory facts or user state, which time decay alone cannot handle.

Future work therefore needs to introduce:

1. **Memory conflict detection:** identify semantic conflicts between old and new memories.
2. **Memory state updates:** revise the existing user profile based on the latest evidence.
3. **Historical version management:** retain necessary historical states and how they changed.
4. **Selective forgetting:** distinguish memories that should be updated, archived, or deleted.

The time decay parameters, time base, and combined weighting mechanism still need to be determined experimentally, and are not part of the current official version.

## 6. Limitations of the Current Approach

The current algorithm is built on the cumulative occurrence frequency of a memory and cannot yet fully represent a memory's actual value.

The main limitations are:

**1. Frequency is not importance.**

Low-frequency information can still have extremely high long-term value, so memories must not be deleted on frequency alone.

**2. Frequency is not truthfulness.**

A memory that recurs repeatedly but is factually wrong should not gain credibility merely from being frequent.

**3. No time sensitivity.**

The current algorithm cannot directly distinguish information that appears stably over the long term from information that appears in a short-term burst.

**4. No semantic conflict handling.**

When a new memory contradicts an old one, weight alone cannot determine which version should be kept.

**5. No complete forgetting decision mechanism.**

A weight below the threshold is only a potential forgetting signal; it should not be treated as a condition for physical deletion.

These issues will be addressed progressively in later iterations of the algorithm.

## 7. Summary

This design started from conventional Min-Max normalization and, in response to the weight imbalance caused by short-term high-frequency data, examined a logarithmic transform, a square-root saturation function, and finally a rational saturation function.

The chosen approach uses a rational function with an independent half-saturation parameter to compute the frequency weight of a memory directly.

The core formula established here is:

$$
w_i^{(\mathrm{freq})}=\frac{f_i}{f_i+c}\qquad(c>0,\ f_i\geq0)
$$

This resolves the initial model's direct dependence on the global maximum and minimum frequencies, lets each memory's frequency score be computed independently, and uses the parameter $c$ to control how fast the weight grows.

Frequency saturation, however, is only a foundational component of a long-term memory forgetting algorithm.

Further work still needs to combine temporal validity, information importance, semantic conflict, and memory state management to gradually form a more complete dynamic memory evaluation mechanism.

**The ultimate goal is not to simply delete low-frequency memories, but to identify, update, archive, or forget memories that no longer hold real value while preserving as much of the user's long-term valid information as possible.**

---

*Slothy · Long-Term Memory Forgetting Algorithm · 2026-11-10*
