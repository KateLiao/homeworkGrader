/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import {
  XCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  AlertCircle,
  Lightbulb,
  BookOpen,
  FileText,
  ImageIcon,
  Tag,
  BrainCircuit,
  Maximize2
} from 'lucide-react';

// --- 模拟数据 ---
const detailedMockData = {
  tags: [
    { label: '学科', value: '数学' },
    { label: '题型', value: '计算推导题' },
    { label: '来源页', value: '第 2 张' },
    { label: '参考来源', value: '模型预答' },
  ],
  studentAnswer: `解：原式 = 4x² - 4x + 1 - 2(x² - 4)\n= 4x² - 4x + 1 - 2x² + 8\n= 2x² - 4x + 8\n\n解：x² - 2x - 3x + 6 = x² + x + 9x + 9 + 4\nx² - 5x + 6 = x² + 10x + 13\n-15x = 7`,
  grading: {
    score: '0.5 / 2',
    subJudgments: '第1小题 错误；第2小题 部分正确',
    errorAnalysis: '（1）计算 -2(x² - 4) 时误为 -2x² + 4，应为 -2x² + 8，导致常数项错误；\n（2）方程推导至 -15x = 7 正确，但未求出 x 的值，解题未完成。',
    suggestions: '注意括号前系数的分配律运算；解方程需写出最终解，不能止步于化简后的等式。'
  },
  explanation: `你在第（1）小题中展开 -2(x² - 4) 时出错，误将其化简为 -2x² + 4，而根据分配律应为 -2x² + 8，导致最终常数项错误，得到 2x² - 4x + 8 而非正确的 2x² - 4x + 9。在第（2）小题中，你正确地将方程两边展开并整理得到 -15x = 7，但未继续求解出 x = -7/15，解题过程未完成，因此仅算部分正确。两小题的错误均源于代数运算中的细节疏漏：一是符号与常数项处理不当，二是未完成方程求解的最后一步。`,
  aiReference: {
    answer: `2x² - 4x + 9; x = -7/15`,
    analysis: `（1）先展开平方项与乘积项：(2x - 1)² = 4x² - 4x + 1，2(x + 2)(x - 2) = 2(x² - 4) = 2x² - 8；再代入原式得：4x² - 4x + 1 - (2x² - 8) = 4x² - 4x + 1 - 2x² + 8 = 2x² - 4x + 9。注意学生解法中误将 -2(x² - 4) 写为 -2x² + 4，实际应为 -2x² + 8，导致常数项错误。\n\n（2）左边展开：(x - 3)(x - 2) = x² - 5x + 6；右边展开：(x + 9)(x + 1) + 4 = x² + x + 9x + 9 + 4 = x² + 10x + 13；移项得：x² - 5x + 6 - x² - 10x - 13 = 0，即 -15x - 7 = 0，解得 x = -7/15。学生解法中右边常数项算错（9+4=13正确），但最后一步写成 -15x = 7，符号错误，应为 -15x = 7? 不，由 x² - 5x + 6 = x² + 10x + 13 移项得 -5x - 10x = 13 - 6，即 -15x = 7，此步学生正确；但最终解应为 x = -7/15，学生未写出解，仅得 -15x = 7，属未完成。`
  },
  knowledgeMapping: {
    confidence: '高',
    status: 'mapped',
    mainPoints: ['完全平方公式', '解一元一次方程（一）——合并同类项与移项'],
    subPoints: ['运用完全平方公式进行运算', '运用平方差公式进行运算'],
    reason: '本题涉及完全平方公式与平方差公式的展开、代数式化简及一元一次方程的移项求解。'
  },
  evidence: [
    '(2x-1)² - 2(x+2)(x-2)',
    '(x-3)(x-2) = (x+9)(x+1) + 4',
    '学生解法中误将 -2(x² - 4) 写为 -2x² + 4'
  ]
};

const questionsList = [
  { id: 'P1_Q2', status: 'correct', stem: '2. 下列算式能用平方差公式计算的是( )' },
  { id: 'P1_Q3', status: 'correct', stem: '3. 下列各式中，为完全平方式的是( ).' },
  { id: 'P1_Q4', status: 'incorrect', stem: '4. 已知 a + b = 4, ab = 15/4, 则 a - b 的值等于 ( )', details: detailedMockData },
  { id: 'P1_Q5', status: 'correct', stem: '5. 如图，下列推理正确的有( )\n①因为∠1 = ∠2，所以b || c...' },
  { id: 'P1_Q6', status: 'correct', stem: '6. 如图，在Rt△ABC中，∠C = 90°，∠BAF ...' },
  { id: 'P1_Q7', status: 'correct', stem: '7. 从数学的观点看，对以下成语或诗句中的事件判断正确的是( )' },
  { id: 'P2_Q1', status: 'incorrect', stem: '8. 从一定高度抛一个瓶盖 100 次，落地后盖面朝下的有 55 次，则下列说法中错误的是( )' },
];

// --- 组件 ---

function QuestionRow({ question, defaultExpanded = false }: { question: any, defaultExpanded?: boolean }) {
  const [isExpanded, setIsExpanded] = useState(defaultExpanded);
  const [activeTab, setActiveTab] = useState('grading'); // 'grading', 'context', 'analysis', 'knowledge'

  const isCorrect = question.status === 'correct';
  const hasDetails = !!question.details;

  return (
    <div className={`bg-white rounded-xl border transition-all duration-200 ${isExpanded ? 'border-indigo-200 shadow-md my-4' : 'border-slate-200 shadow-sm hover:border-indigo-300 mb-3'}`}>
      {/* 列表行 Header */}
      <div 
        className="flex items-center p-4 cursor-pointer select-none"
        onClick={() => setIsExpanded(!isExpanded)}
      >
        <div className="w-20 shrink-0 text-indigo-600 font-medium text-sm">
          {question.id}
        </div>
        
        <div className="w-24 shrink-0">
          {isCorrect ? (
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-bold bg-emerald-50 text-emerald-600 border border-emerald-200">
              <CheckCircle2 className="w-3.5 h-3.5" /> 正确
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-bold bg-red-50 text-red-600 border border-red-200">
              <XCircle className="w-3.5 h-3.5" /> 错误
            </span>
          )}
        </div>

        <div className="flex-1 truncate text-[15px] text-slate-700 pr-4">
          {question.stem}
        </div>

        <div className="shrink-0 text-slate-400">
          {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
        </div>
      </div>

      {/* 展开内容区 */}
      {isExpanded && (
        <div className="border-t border-slate-100 bg-slate-50/50 rounded-b-xl overflow-hidden">
          {!hasDetails ? (
            <div className="p-8 text-center text-slate-400 text-sm">
              此题无详细解析数据 (Mock)
            </div>
          ) : (
            <div className="flex flex-col">
              {/* Tab 导航 */}
              <div className="flex border-b border-slate-200 px-4 bg-white">
                {[
                  { id: 'grading', label: '批改结果', icon: AlertCircle },
                  { id: 'context', label: '原题与作答', icon: FileText },
                  { id: 'analysis', label: '深度解析', icon: BrainCircuit },
                  { id: 'knowledge', label: '知识点映射', icon: Tag },
                ].map(tab => {
                  const Icon = tab.icon;
                  const isActive = activeTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      onClick={() => setActiveTab(tab.id)}
                      className={`flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 transition-colors ${
                        isActive 
                          ? 'border-indigo-600 text-indigo-600' 
                          : 'border-transparent text-slate-500 hover:text-slate-700 hover:border-slate-300'
                      }`}
                    >
                      <Icon className="w-4 h-4" />
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              {/* Tab 内容 */}
              <div className="p-5 md:p-6 bg-white">
                
                {/* 1. 批改结果 Tab */}
                {activeTab === 'grading' && (
                  <div className="space-y-6 animate-in fade-in slide-in-from-bottom-2 duration-300">
                    <div className="flex items-center justify-between bg-red-50 p-4 rounded-xl border border-red-100">
                      <div>
                        <h3 className="text-sm font-bold text-red-800 mb-1">判定：{question.details.grading.subJudgments}</h3>
                        <p className="text-sm text-red-600/80">得分：{question.details.grading.score}</p>
                      </div>
                      <XCircle className="w-8 h-8 text-red-400 opacity-50" />
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div className="space-y-3">
                        <h3 className="text-sm font-bold text-slate-800 flex items-center gap-2">
                          <AlertCircle className="w-4 h-4 text-red-500" /> 错因分析
                        </h3>
                        <div className="bg-slate-50 p-4 rounded-xl border border-slate-100 text-[14px] leading-relaxed text-slate-700 whitespace-pre-wrap">
                          {question.details.grading.errorAnalysis}
                        </div>
                      </div>
                      <div className="space-y-3">
                        <h3 className="text-sm font-bold text-slate-800 flex items-center gap-2">
                          <Lightbulb className="w-4 h-4 text-amber-500" /> 改进建议
                        </h3>
                        <div className="bg-amber-50/50 p-4 rounded-xl border border-amber-100 text-[14px] leading-relaxed text-amber-900/80">
                          {question.details.grading.suggestions}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* 2. 原题与作答 Tab */}
                {activeTab === 'context' && (
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 animate-in fade-in slide-in-from-bottom-2 duration-300">
                    <div className="space-y-3">
                      <h3 className="text-sm font-bold text-slate-800 flex items-center gap-2 justify-between">
                        <span className="flex items-center gap-2"><ImageIcon className="w-4 h-4 text-slate-400" /> 题目信息</span>
                        <button className="text-xs text-indigo-600 hover:underline flex items-center gap-1"><Maximize2 className="w-3 h-3"/> 查看原图</button>
                      </h3>
                      <div className="bg-slate-50 p-4 rounded-xl border border-slate-100">
                        <div className="flex flex-wrap gap-2 mb-4">
                          {question.details.tags.map((tag: any) => (
                            <span key={tag.label} className="inline-flex items-center px-2 py-1 rounded text-xs font-medium bg-white text-slate-600 border border-slate-200">
                              <span className="text-slate-400 mr-1">{tag.label}:</span> {tag.value}
                            </span>
                          ))}
                        </div>
                        <p className="text-[15px] font-medium text-slate-800">{question.stem}</p>
                      </div>
                    </div>

                    <div className="space-y-3">
                      <h3 className="text-sm font-bold text-slate-800 flex items-center gap-2">
                        <FileText className="w-4 h-4 text-slate-400" /> 学生作答 (OCR)
                      </h3>
                      <pre className="bg-slate-800 text-slate-200 p-4 rounded-xl text-[14px] leading-relaxed font-mono whitespace-pre-wrap overflow-x-auto">
                        {question.details.studentAnswer}
                      </pre>
                    </div>
                  </div>
                )}

                {/* 3. 深度解析 Tab */}
                {activeTab === 'analysis' && (
                  <div className="space-y-6 animate-in fade-in slide-in-from-bottom-2 duration-300">
                    <div className="space-y-3">
                      <h3 className="text-sm font-bold text-slate-800 flex items-center gap-2">
                        <BookOpen className="w-4 h-4 text-indigo-500" /> 错题讲解
                      </h3>
                      <div className="bg-indigo-50/30 p-5 rounded-xl border border-indigo-100 text-[15px] leading-relaxed text-slate-700">
                        {question.details.explanation}
                      </div>
                    </div>

                    <div className="space-y-3">
                      <h3 className="text-sm font-bold text-slate-800 flex items-center gap-2">
                        <BrainCircuit className="w-4 h-4 text-emerald-500" /> AI 参考解题
                      </h3>
                      <div className="bg-emerald-50/30 p-5 rounded-xl border border-emerald-100 space-y-4">
                        <div>
                          <span className="text-xs font-bold text-emerald-600 uppercase tracking-wider mb-1 block">参考答案</span>
                          <div className="font-mono text-[15px] font-medium text-emerald-900">{question.details.aiReference.answer}</div>
                        </div>
                        <hr className="border-emerald-100" />
                        <div>
                          <span className="text-xs font-bold text-emerald-600 uppercase tracking-wider mb-2 block">详细解析</span>
                          <div className="text-[14px] leading-relaxed text-slate-700 whitespace-pre-wrap">
                            {question.details.aiReference.analysis}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* 4. 知识点映射 Tab */}
                {activeTab === 'knowledge' && (
                  <div className="space-y-6 animate-in fade-in slide-in-from-bottom-2 duration-300">
                    <div className="flex gap-3">
                      <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200">
                        置信度: {question.details.knowledgeMapping.confidence}
                      </span>
                      <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-600 border border-slate-200">
                        状态: {question.details.knowledgeMapping.status}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div className="space-y-4">
                        <div>
                          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2">主知识点</h3>
                          <div className="flex flex-wrap gap-2">
                            {question.details.knowledgeMapping.mainPoints.map((pt: string) => (
                              <span key={pt} className="inline-flex items-center px-3 py-1.5 rounded-lg text-sm font-medium bg-yellow-50 text-yellow-800 border border-yellow-200">
                                {pt}
                              </span>
                            ))}
                          </div>
                        </div>
                        <div>
                          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2">测试点细项</h3>
                          <div className="flex flex-wrap gap-2">
                            {question.details.knowledgeMapping.subPoints.map((pt: string) => (
                              <span key={pt} className="inline-flex items-center px-3 py-1.5 rounded-lg text-sm font-medium bg-slate-50 text-slate-600 border border-slate-200">
                                {pt}
                              </span>
                            ))}
                          </div>
                        </div>
                      </div>

                      <div className="space-y-4">
                        <div>
                          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2">匹配理由</h3>
                          <p className="text-[14px] text-slate-600 bg-slate-50 p-3 rounded-lg border border-slate-100">
                            {question.details.knowledgeMapping.reason}
                          </p>
                        </div>
                        <div>
                          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2">证据片段</h3>
                          <ul className="space-y-2">
                            {question.details.evidence.map((ev: string, idx: number) => (
                              <li key={idx} className="flex items-start gap-2 text-[13px] text-slate-600 bg-slate-50 p-2 rounded border border-slate-100">
                                <span className="mt-1.5 w-1 h-1 rounded-full bg-blue-400 shrink-0"></span>
                                <span className="font-mono">{ev}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <div className="min-h-screen bg-slate-50/80 p-4 md:p-6 lg:p-8 font-sans text-slate-800">
      <div className="max-w-5xl mx-auto space-y-6">
        
        {/* 顶部导航/标题区 */}
        <header className="flex items-center justify-between pb-4 border-b border-slate-200 mb-6">
          <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2">
            <BrainCircuit className="w-7 h-7 text-indigo-600" />
            作业批改结果
          </h1>
          <div className="flex items-center gap-4 text-sm">
            <div className="flex items-center gap-1.5 bg-white px-3 py-1.5 rounded-full border border-slate-200 shadow-sm">
              <span className="text-slate-500">总分:</span>
              <span className="font-bold text-slate-800">85/100</span>
            </div>
            <div className="flex items-center gap-1.5 text-slate-500">
              <CheckCircle2 className="w-4 h-4 text-emerald-500"/> 
              <span>批改完成</span>
            </div>
          </div>
        </header>

        {/* 题目列表区 */}
        <div className="space-y-1">
          {questionsList.map((q, index) => (
            <QuestionRow 
              key={q.id} 
              question={q} 
              defaultExpanded={q.id === 'P1_Q4'} // 默认展开有详细数据的那一题
            />
          ))}
        </div>

      </div>
    </div>
  );
}

