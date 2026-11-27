<h1 align="center">GenVidCritic</h1>

<p align="center"><strong>Rubric-conditioned reward models for generated video</strong></p>

<p align="center">
  <a href="https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0">Download 4B</a> ·
  <a href="#evaluation-leaderboard">Leaderboard</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/training.md">Training</a>
</p>

![GenVidCritic training architecture, scalar scores and same-prompt preferences](assets/architecture.png)

## Method

A generated clip can be visually strong and still miss the prompt, move unsteadily, or show implausible interactions. GenVidCritic takes the clip, its generation prompt, and a rubric, then scores each dimension in one forward pass. The same scores can rank videos made for the same prompt.

| Dimension | What the model evaluates |
| :--- | :--- |
| **Cinematography** | Composition, lighting, framing, color, and camera work |
| **Instruction following** | Match to the prompt and absence of unrelated elements |
| **Motion** | Continuity and stability of subject and camera motion |
| **Physics** | Plausibility of visible interactions, trajectories, and object behavior |

A shared four-output head reads the final hidden state of Qwen3.5. We train the head and language attention LoRA with a Huber score loss and a tie-aware Bradley–Terry loss on same-prompt pairs. Pair labels are derived from the original 1–5 grades. The model returns raw continuous scores.

## Evaluation leaderboard

GenVidCritic-4B improves on zero-shot Qwen3.5-4B across all four dimensions of the 611-video VGIF validation split. The largest SRCC gain is in instruction following, from 0.288 to 0.573. The full comparison covers 14 models and eight benchmarks. **Bold** and <ins>underlined</ins> cells indicate the best and second-best score within each evaluation column.

[Cinematography](#cinematography) · [Instruction following](#instruction-following) · [Motion](#motion) · [Physics](#physics) · [Inference time](#inference-time) · [Full CSV](docs/leaderboard.csv)

### Cinematography

<table>
<thead>
<tr><th scope="col" rowspan="2">Model</th><th scope="col" rowspan="2">Size</th><th scope="colgroup" colspan="1" align="center">VGIF</th><th scope="colgroup" colspan="2" align="center">VS-Bench-v2</th><th scope="colgroup" colspan="2" align="center">MJ-Video</th><th scope="colgroup" colspan="1" align="center">AesVideo</th><th scope="colgroup" colspan="1" align="center">VGen-RB</th></tr>
<tr><th scope="col" align="center">SRCC</th><th scope="col" align="center">SRCC</th><th scope="col" align="center">PLCC</th><th scope="col" align="center">Pref.</th><th scope="col" align="center">Cls.</th><th scope="col" align="center">Pref.</th><th scope="col" align="center">Pref.</th></tr>
</thead>
<tbody>
<tr><th scope="row">CLIP-L/14</th><td align="center">ViT-L</td><td align="right">-0.009</td><td align="right">0.098</td><td align="right">11.57</td><td align="right">42.11</td><td align="right">—</td><td align="right">55.14</td><td align="right">47.57</td></tr>
<tr><th scope="row">HPSv2.1</th><td align="center">ViT-H</td><td align="right">0.250</td><td align="right">0.248</td><td align="right">27.14</td><td align="right">65.79</td><td align="right">—</td><td align="right">66.65</td><td align="right">62.71</td></tr>
<tr><th scope="row">VideoReward / VideoAlign</th><td align="center">2B</td><td align="right">0.167</td><td align="right">0.488</td><td align="right">46.36</td><td align="right"><strong>74.67</strong></td><td align="right"><strong>79.36</strong></td><td align="right">52.35</td><td align="right"><strong>75.47</strong></td></tr>
<tr><th scope="row">UnifiedReward 2.0 APS</th><td align="center">4B</td><td align="right">0.361</td><td align="right">0.463</td><td align="right">55.10</td><td align="right">69.74</td><td align="right">30.57</td><td align="right">60.33</td><td align="right">68.13</td></tr>
<tr><th scope="row">DeQA-Score</th><td align="center">7B</td><td align="right">0.318</td><td align="right">0.377</td><td align="right">44.87</td><td align="right">64.47</td><td align="right">18.57</td><td align="right"><strong>69.29</strong></td><td align="right"><ins>69.51</ins></td></tr>
<tr><th scope="row">Q-Align</th><td align="center">~7B</td><td align="right">0.251</td><td align="right">0.455</td><td align="right">54.71</td><td align="right">64.47</td><td align="right">14.77</td><td align="right">61.73</td><td align="right">52.95</td></tr>
<tr><th scope="row">Q-Insight</th><td align="center">7B</td><td align="right">0.284</td><td align="right">0.333</td><td align="right">41.05</td><td align="right">65.79</td><td align="right">12.72</td><td align="right"><ins>67.87</ins></td><td align="right">66.38</td></tr>
<tr><th scope="row">UnifiedReward</th><td align="center">7B</td><td align="right">0.439</td><td align="right"><ins>0.536</ins></td><td align="right"><ins>58.61</ins></td><td align="right">51.32</td><td align="right">43.50</td><td align="right">19.29</td><td align="right">39.55</td></tr>
<tr><th scope="row">VideoPhy2-AutoEval</th><td align="center">7B</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><th scope="row">VideoScore2</th><td align="center">7B</td><td align="right">0.365</td><td align="right"><strong>0.593</strong></td><td align="right"><strong>60.13</strong></td><td align="right">42.11</td><td align="right">22.50</td><td align="right">38.34</td><td align="right">53.13</td></tr>
<tr><th scope="row">VideoScore-v1.1</th><td align="center">8B</td><td align="right">0.101</td><td align="right">0.449</td><td align="right">49.00</td><td align="right">17.11</td><td align="right">13.69</td><td align="right">22.68</td><td align="right">30.66</td></tr>
<tr><th scope="row">VisionReward-Video</th><td align="center">13B</td><td align="right">0.407</td><td align="right">0.434</td><td align="right">46.61</td><td align="right"><ins>72.37</ins></td><td align="right">35.21</td><td align="right">52.03</td><td align="right">59.14</td></tr>
<tr><th scope="row">Qwen3.5-4B (Base)</th><td align="center">4B</td><td align="right"><ins>0.506</ins></td><td align="right">0.415</td><td align="right">43.18</td><td align="right">38.16</td><td align="right">24.48</td><td align="right">25.51</td><td align="right">18.33</td></tr>
<tr><th scope="row"><strong>GenVidCritic-4B</strong></th><td align="center">4B</td><td align="right"><strong>0.620</strong></td><td align="right">0.427</td><td align="right">46.86</td><td align="right">61.84</td><td align="right"><ins>77.04</ins></td><td align="right">63.55</td><td align="right">53.72</td></tr>
</tbody>
</table>

### Instruction following

<table>
<thead>
<tr><th scope="col" rowspan="2">Model</th><th scope="col" rowspan="2">Size</th><th scope="colgroup" colspan="1" align="center">VGIF</th><th scope="colgroup" colspan="2" align="center">VS-Bench-v2</th><th scope="colgroup" colspan="2" align="center">VideoPhy2</th><th scope="colgroup" colspan="2" align="center">MJ-Video</th><th scope="colgroup" colspan="1" align="center">VGen-RB</th></tr>
<tr><th scope="col" align="center">SRCC</th><th scope="col" align="center">SRCC</th><th scope="col" align="center">PLCC</th><th scope="col" align="center">SRCC</th><th scope="col" align="center">PLCC</th><th scope="col" align="center">Pref.</th><th scope="col" align="center">Cls.</th><th scope="col" align="center">Pref.</th></tr>
</thead>
<tbody>
<tr><th scope="row">CLIP-L/14</th><td align="center">ViT-L</td><td align="right">-0.047</td><td align="right">0.158</td><td align="right">20.87</td><td align="right">0.191</td><td align="right">19.29</td><td align="right">62.80</td><td align="right">—</td><td align="right">58.96</td></tr>
<tr><th scope="row">HPSv2.1</th><td align="center">ViT-H</td><td align="right">0.198</td><td align="right">0.308</td><td align="right">37.21</td><td align="right">0.169</td><td align="right">17.74</td><td align="right"><ins>67.68</ins></td><td align="right">—</td><td align="right">61.02</td></tr>
<tr><th scope="row">VideoReward / VideoAlign</th><td align="center">2B</td><td align="right"><ins>0.405</ins></td><td align="right">0.468</td><td align="right">48.31</td><td align="right"><ins>0.429</ins></td><td align="right">34.54</td><td align="right"><strong>76.73</strong></td><td align="right">38.99</td><td align="right"><strong>72.23</strong></td></tr>
<tr><th scope="row">UnifiedReward 2.0 APS</th><td align="center">4B</td><td align="right">0.212</td><td align="right">0.304</td><td align="right">35.06</td><td align="right">0.296</td><td align="right">31.60</td><td align="right">63.64</td><td align="right"><strong>74.23</strong></td><td align="right">57.83</td></tr>
<tr><th scope="row">DeQA-Score</th><td align="center">7B</td><td align="right">0.148</td><td align="right">0.159</td><td align="right">23.96</td><td align="right">0.092</td><td align="right">3.55</td><td align="right">46.06</td><td align="right">51.20</td><td align="right">53.27</td></tr>
<tr><th scope="row">Q-Align</th><td align="center">~7B</td><td align="right">0.100</td><td align="right">0.260</td><td align="right">34.01</td><td align="right">0.138</td><td align="right">5.52</td><td align="right">49.09</td><td align="right">31.74</td><td align="right">51.06</td></tr>
<tr><th scope="row">Q-Insight</th><td align="center">7B</td><td align="right">0.134</td><td align="right">0.186</td><td align="right">25.44</td><td align="right">0.071</td><td align="right">22.45</td><td align="right">43.64</td><td align="right">42.86</td><td align="right">53.15</td></tr>
<tr><th scope="row">UnifiedReward</th><td align="center">7B</td><td align="right">0.223</td><td align="right">0.429</td><td align="right">43.91</td><td align="right">0.386</td><td align="right">34.57</td><td align="right">34.55</td><td align="right">21.98</td><td align="right">36.66</td></tr>
<tr><th scope="row">VideoPhy2-AutoEval</th><td align="center">7B</td><td align="right">0.174</td><td align="right">0.338</td><td align="right">35.42</td><td align="right">0.420</td><td align="right">38.64</td><td align="right">21.21</td><td align="right">38.97</td><td align="right">21.59</td></tr>
<tr><th scope="row">VideoScore2</th><td align="center">7B</td><td align="right">0.340</td><td align="right"><strong>0.613</strong></td><td align="right"><ins>62.60</ins></td><td align="right">0.412</td><td align="right"><ins>41.08</ins></td><td align="right">51.83</td><td align="right">48.58</td><td align="right">48.87</td></tr>
<tr><th scope="row">VideoScore-v1.1</th><td align="center">8B</td><td align="right">-0.040</td><td align="right">0.296</td><td align="right">30.90</td><td align="right">0.130</td><td align="right">11.61</td><td align="right">20.61</td><td align="right"><ins>64.19</ins></td><td align="right">30.76</td></tr>
<tr><th scope="row">VisionReward-Video</th><td align="center">13B</td><td align="right">0.298</td><td align="right">0.420</td><td align="right">45.66</td><td align="right">0.349</td><td align="right">35.66</td><td align="right">65.45</td><td align="right">57.47</td><td align="right">61.04</td></tr>
<tr><th scope="row">Qwen3.5-4B (Base)</th><td align="center">4B</td><td align="right">0.288</td><td align="right">0.458</td><td align="right">47.32</td><td align="right">0.217</td><td align="right">21.58</td><td align="right">36.59</td><td align="right">12.26</td><td align="right">12.35</td></tr>
<tr><th scope="row"><strong>GenVidCritic-4B</strong></th><td align="center">4B</td><td align="right"><strong>0.573</strong></td><td align="right"><ins>0.611</ins></td><td align="right"><strong>63.26</strong></td><td align="right"><strong>0.510</strong></td><td align="right"><strong>51.15</strong></td><td align="right"><ins>67.68</ins></td><td align="right">62.19</td><td align="right"><ins>67.18</ins></td></tr>
</tbody>
</table>

### Motion

<table>
<thead>
<tr><th scope="col" rowspan="2">Model</th><th scope="col" rowspan="2">Size</th><th scope="colgroup" colspan="1" align="center">VGIF</th><th scope="colgroup" colspan="2" align="center">MJ-Video</th><th scope="colgroup" colspan="1" align="center">VGen-RB</th></tr>
<tr><th scope="col" align="center">SRCC</th><th scope="col" align="center">Pref.</th><th scope="col" align="center">Cls.</th><th scope="col" align="center">Pref.</th></tr>
</thead>
<tbody>
<tr><th scope="row">CLIP-L/14</th><td align="center">ViT-L</td><td align="right">-0.075</td><td align="right">52.74</td><td align="right">—</td><td align="right">47.54</td></tr>
<tr><th scope="row">HPSv2.1</th><td align="center">ViT-H</td><td align="right">0.228</td><td align="right">65.75</td><td align="right">—</td><td align="right"><ins>62.12</ins></td></tr>
<tr><th scope="row">VideoReward / VideoAlign</th><td align="center">2B</td><td align="right">0.029</td><td align="right"><strong>67.13</strong></td><td align="right">—</td><td align="right"><strong>74.71</strong></td></tr>
<tr><th scope="row">UnifiedReward 2.0 APS</th><td align="center">4B</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><th scope="row">DeQA-Score</th><td align="center">7B</td><td align="right">—</td><td align="right">—</td><td align="right">52.40</td><td align="right">—</td></tr>
<tr><th scope="row">Q-Align</th><td align="center">~7B</td><td align="right">—</td><td align="right">—</td><td align="right">26.41</td><td align="right">—</td></tr>
<tr><th scope="row">Q-Insight</th><td align="center">7B</td><td align="right">—</td><td align="right">—</td><td align="right">28.07</td><td align="right">—</td></tr>
<tr><th scope="row">UnifiedReward</th><td align="center">7B</td><td align="right">—</td><td align="right">—</td><td align="right">18.16</td><td align="right">—</td></tr>
<tr><th scope="row">VideoPhy2-AutoEval</th><td align="center">7B</td><td align="right">—</td><td align="right">—</td><td align="right">7.89</td><td align="right">—</td></tr>
<tr><th scope="row">VideoScore2</th><td align="center">7B</td><td align="right">—</td><td align="right">—</td><td align="right">66.79</td><td align="right">—</td></tr>
<tr><th scope="row">VideoScore-v1.1</th><td align="center">8B</td><td align="right">0.059</td><td align="right">32.88</td><td align="right"><ins>79.22</ins></td><td align="right">34.28</td></tr>
<tr><th scope="row">VisionReward-Video</th><td align="center">13B</td><td align="right"><ins>0.371</ins></td><td align="right">60.96</td><td align="right">68.25</td><td align="right">61.45</td></tr>
<tr><th scope="row">Qwen3.5-4B (Base)</th><td align="center">4B</td><td align="right">0.306</td><td align="right">33.56</td><td align="right">19.64</td><td align="right">24.75</td></tr>
<tr><th scope="row"><strong>GenVidCritic-4B</strong></th><td align="center">4B</td><td align="right"><strong>0.463</strong></td><td align="right"><ins>67.12</ins></td><td align="right"><strong>87.64</strong></td><td align="right">56.59</td></tr>
</tbody>
</table>

### Physics

<table>
<thead>
<tr><th scope="col" rowspan="2">Model</th><th scope="col" rowspan="2">Size</th><th scope="colgroup" colspan="1" align="center">VGIF</th><th scope="colgroup" colspan="2" align="center">VS-Bench-v2</th><th scope="colgroup" colspan="2" align="center">VideoPhy2</th><th scope="colgroup" colspan="1" align="center">PhyGround</th><th scope="colgroup" colspan="1" align="center">Rapidata</th></tr>
<tr><th scope="col" align="center">SRCC</th><th scope="col" align="center">SRCC</th><th scope="col" align="center">PLCC</th><th scope="col" align="center">SRCC</th><th scope="col" align="center">PLCC</th><th scope="col" align="center">SRCC</th><th scope="col" align="center">Pref.</th></tr>
</thead>
<tbody>
<tr><th scope="row">CLIP-L/14</th><td align="center">ViT-L</td><td align="right">-0.176</td><td align="right">0.063</td><td align="right">5.95</td><td align="right">0.020</td><td align="right">1.86</td><td align="right">0.029</td><td align="right">52.23</td></tr>
<tr><th scope="row">HPSv2.1</th><td align="center">ViT-H</td><td align="right">0.169</td><td align="right">0.150</td><td align="right">15.43</td><td align="right">0.059</td><td align="right">5.61</td><td align="right">0.085</td><td align="right">50.95</td></tr>
<tr><th scope="row">VideoReward / VideoAlign</th><td align="center">2B</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><th scope="row">UnifiedReward 2.0 APS</th><td align="center">4B</td><td align="right">0.085</td><td align="right">0.400</td><td align="right">42.21</td><td align="right">0.248</td><td align="right">25.70</td><td align="right">0.211</td><td align="right">56.40</td></tr>
<tr><th scope="row">DeQA-Score</th><td align="center">7B</td><td align="right">0.079</td><td align="right">0.264</td><td align="right">29.73</td><td align="right">0.066</td><td align="right">2.14</td><td align="right">0.146</td><td align="right">55.63</td></tr>
<tr><th scope="row">Q-Align</th><td align="center">~7B</td><td align="right">0.067</td><td align="right">0.335</td><td align="right">37.78</td><td align="right">0.056</td><td align="right">2.70</td><td align="right">-0.002</td><td align="right">51.00</td></tr>
<tr><th scope="row">Q-Insight</th><td align="center">7B</td><td align="right">0.055</td><td align="right">0.233</td><td align="right">27.54</td><td align="right">0.055</td><td align="right">4.98</td><td align="right">0.144</td><td align="right"><strong>58.38</strong></td></tr>
<tr><th scope="row">UnifiedReward</th><td align="center">7B</td><td align="right">0.309</td><td align="right"><strong>0.534</strong></td><td align="right"><strong>53.64</strong></td><td align="right">0.254</td><td align="right">22.78</td><td align="right">0.243</td><td align="right">20.62</td></tr>
<tr><th scope="row">VideoPhy2-AutoEval</th><td align="center">7B</td><td align="right">0.056</td><td align="right">0.245</td><td align="right">25.41</td><td align="right"><strong>0.360</strong></td><td align="right"><ins>29.84</ins></td><td align="right"><ins>0.248</ins></td><td align="right">12.12</td></tr>
<tr><th scope="row">VideoScore2</th><td align="center">7B</td><td align="right">0.223</td><td align="right"><ins>0.515</ins></td><td align="right"><ins>52.73</ins></td><td align="right">0.157</td><td align="right">17.57</td><td align="right">0.182</td><td align="right">40.58</td></tr>
<tr><th scope="row">VideoScore-v1.1</th><td align="center">8B</td><td align="right">0.168</td><td align="right">0.489</td><td align="right">47.00</td><td align="right">0.167</td><td align="right">13.09</td><td align="right">0.072</td><td align="right">16.65</td></tr>
<tr><th scope="row">VisionReward-Video</th><td align="center">13B</td><td align="right">0.304</td><td align="right">0.377</td><td align="right">38.43</td><td align="right">0.174</td><td align="right">17.40</td><td align="right">0.185</td><td align="right">43.38</td></tr>
<tr><th scope="row">Qwen3.5-4B (Base)</th><td align="center">4B</td><td align="right"><ins>0.316</ins></td><td align="right">0.415</td><td align="right">37.02</td><td align="right">0.216</td><td align="right">17.04</td><td align="right">0.178</td><td align="right">19.99</td></tr>
<tr><th scope="row"><strong>GenVidCritic-4B</strong></th><td align="center">4B</td><td align="right"><strong>0.489</strong></td><td align="right">0.454</td><td align="right">46.46</td><td align="right"><ins>0.299</ins></td><td align="right"><strong>30.02</strong></td><td align="right"><strong>0.295</strong></td><td align="right"><ins>58.14</ins></td></tr>
</tbody>
</table>

### Inference time

Mean wall time per video on VideoPhy2 under shared-GPU conditions. Lower is faster.

<table>
<thead>
<tr><th scope="col">Model</th><th scope="col">Size</th><th scope="col" align="center">Seconds per video</th></tr>
</thead>
<tbody>
<tr><th scope="row">CLIP-L/14</th><td align="center">ViT-L</td><td align="right">1.00</td></tr>
<tr><th scope="row">HPSv2.1</th><td align="center">ViT-H</td><td align="right">0.83</td></tr>
<tr><th scope="row">VideoReward / VideoAlign</th><td align="center">2B</td><td align="right">1.37</td></tr>
<tr><th scope="row">UnifiedReward 2.0 APS</th><td align="center">4B</td><td align="right">6.18</td></tr>
<tr><th scope="row">DeQA-Score</th><td align="center">7B</td><td align="right"><strong>0.76</strong></td></tr>
<tr><th scope="row">Q-Align</th><td align="center">~7B</td><td align="right">2.37</td></tr>
<tr><th scope="row">Q-Insight</th><td align="center">7B</td><td align="right">46.64</td></tr>
<tr><th scope="row">UnifiedReward</th><td align="center">7B</td><td align="right">1.84</td></tr>
<tr><th scope="row">VideoPhy2-AutoEval</th><td align="center">7B</td><td align="right">1.94</td></tr>
<tr><th scope="row">VideoScore2</th><td align="center">7B</td><td align="right">13.24</td></tr>
<tr><th scope="row">VideoScore-v1.1</th><td align="center">8B</td><td align="right">5.22</td></tr>
<tr><th scope="row">VisionReward-Video</th><td align="center">13B</td><td align="right">5.42</td></tr>
<tr><th scope="row">Qwen3.5-4B (Base)</th><td align="center">4B</td><td align="right">2.85</td></tr>
<tr><th scope="row"><strong>GenVidCritic-4B</strong></th><td align="center">4B</td><td align="right">1.12</td></tr>
</tbody>
</table>

**Metric guide.** SRCC and PLCC are Spearman and Pearson correlations. Pref. measures accuracy on strict preference pairs. Cls. measures classification accuracy under the benchmark-specific mapping. PLCC, Pref. and Cls. are displayed on a ×100 scale. MJ-Video Motion Cls. uses a proxy based on physical commonsense or overall-quality labels. A dash marks an unsupported dimension or an unavailable classification mapping. VGen-RB is VideoGen-RewardBench. Frame-based references use an image-derived score averaged across frames. The comparison includes local evaluations and previously reported results. [VideoScore2](https://tiger-ai-lab.github.io/VideoScore2/)

## Model family

| Model | Backbone | Status |
| :--- | :--- | :--- |
| **GenVidCritic-4B** | Qwen3.5-4B | [LoRA and reward head](https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0) |
| **GenVidCritic-9B** | Qwen3.5-9B | In development |

We plan to release future family checkpoints and verified results on GitHub and Hugging Face.

## Quick start

Use Python 3.10 or newer, a BF16-capable CUDA GPU, and `ffmpeg` and `ffprobe` on your PATH. Install the CUDA-enabled Torch packages for your system and the dependencies in `requirements.txt`. Download and extract `GenVidCritic-4B-LoRA-v0.1.0.zip` from the [GitHub release](https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0).

```bash
python -m pip install -r requirements.txt
python scripts/score.py \
  --checkpoint GenVidCritic-4B-LoRA-v0.1.0 \
  --video sample.mp4 \
  --prompt "A woman pours tea into a ceramic cup by a window."
```

The script downloads the pinned Qwen3.5-4B backbone and loads both `adapter_model.safetensors` and `reward_head.safetensors`. Both are required to reproduce the scorer. It prints the four scores as JSON with keys `Cin`, `Pur`, `Mot`, and `Phy`. The default rubric covers the four dimensions. Pass `--rubric path/to/rubric.json` for a prompt-specific rubric in the shape of [`generic_rubric.json`](scripts/generic_rubric.json). For ranking, score both clips with the same prompt and rubric, then compare the two values in the dimension of interest.

The demo accepts short clips, samples native frames at 2 FPS, and uses up to 64 sampled frames. It evaluates visible content without an audio input. Low frame rate sampling can miss brief defects. Use the scores as one signal in a video review workflow.

## Training

The training entry point uses the 4B recipe with full same-prompt groups, gradient replay, and validation after each epoch. See [training and data format](docs/training.md) for the CLI and expected dataset manifests.

## Acknowledgments

GenVidCritic builds on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and uses the tie-aware ranking formulation used in [VideoAlign](https://github.com/KlingAIResearch/VideoAlign). Thanks to the creators of the benchmark datasets and evaluation protocols used in this release.
