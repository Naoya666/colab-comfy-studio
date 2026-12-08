import { useCallback, useEffect, useState } from 'react';
import {
  BookOpen,
  Bot,
  Check,
  Copy,
  Layers,
  Palette,
  ScanText,
  Sparkles,
  Trash2,
} from 'lucide-react';
import {
  type CuAccount,
  type GalleryAsset,
  type GpuJob,
  type Provider,
} from '../lib/gpu-api';
import type { GpuAccount } from '../components/AccountDirectory';
import {
  ImageReverseModal,
  type ReverseApplyMode,
  type ReverseLaunchSource,
} from '../components/ImageReverseModal';
import {
  LlmPromptAssistantDrawer,
  type LlmBackfillPayload,
} from '../components/LlmPromptAssistantDrawer';
import { PromptLibraryModal } from '../components/PromptLibraryModal';
import { DanbooruModal } from '../components/DanbooruModal';
import { PoseWearModal } from '../components/PoseWearModal';
import { addPromptFavorite } from '../lib/prompt-library-api';
import type { PromptDialect } from '../lib/prompt-dialect';
import { Card, Segmented } from '../components/ui';
import styles from '../gpu.module.css';

const SCRATCH_STORAGE_KEY = 'studio-prompt-tools-scratch-v1';

interface PromptScratch {
  positive: string;
  negative: string;
  dialect: PromptDialect;
}

function loadScratch(): PromptScratch {
  try {
    const raw = localStorage.getItem(SCRATCH_STORAGE_KEY);
    if (!raw) return { positive: '', negative: '', dialect: 'anima' };
    const parsed = JSON.parse(raw) as Partial<PromptScratch>;
    return {
      positive: typeof parsed.positive === 'string' ? parsed.positive : '',
      negative: typeof parsed.negative === 'string' ? parsed.negative : '',
      dialect: parsed.dialect === 'natural' ? 'natural' : 'anima',
    };
  } catch {
    return { positive: '', negative: '', dialect: 'anima' };
  }
}

function appendTags(current: string, incoming: string[]): string {
  const clean = incoming.map((s) => s.trim()).filter(Boolean);
  if (!clean.length) return current;
  const base = current.trim();
  const joined = clean.join(', ');
  if (!base) return joined;
  return base.endsWith(',') ? `${base} ${joined}` : `${base}, ${joined}`;
}

export interface PromptToolsPageProps {
  projectId: string | null;
  realEnabled: boolean;
  provider: Provider;
  accounts: GpuAccount[];
  balances?: CuAccount[];
  gallery: GalleryAsset[];
  reverseLaunch?: ReverseLaunchSource | null;
  onConsumeReverseLaunch?: () => void;
  reverseReview?: GpuJob | null;
  onConsumeReverseReview?: () => void;
  llmLaunchAsset?: GalleryAsset | null;
  onConsumeLlmLaunchAsset?: () => void;
  onJob?: (job: GpuJob) => void;
  onOpenSettings?: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

export function PromptToolsPage({
  projectId,
  realEnabled,
  provider,
  accounts,
  balances,
  gallery,
  reverseLaunch = null,
  onConsumeReverseLaunch,
  reverseReview = null,
  onConsumeReverseReview,
  llmLaunchAsset = null,
  onConsumeLlmLaunchAsset,
  onJob,
  onOpenSettings,
  onToast,
}: PromptToolsPageProps) {
  const [scratch, setScratch] = useState<PromptScratch>(() => loadScratch());
  const [targetField, setTargetField] = useState<'positive' | 'negative'>('positive');
  const [copiedField, setCopiedField] = useState<'positive' | 'negative' | null>(null);

  const [reverseOpen, setReverseOpen] = useState(false);
  const [activeReverseSource, setActiveReverseSource] = useState<ReverseLaunchSource | null>(null);
  const [activeReverseJob, setActiveReverseJob] = useState<GpuJob | null>(null);

  const [llmOpen, setLlmOpen] = useState(false);
  const [activeLlmAsset, setActiveLlmAsset] = useState<GalleryAsset | null>(null);

  const [promptLibTab, setPromptLibTab] = useState<'prompts' | 'wildcards' | null>(null);
  const [danbooruOpen, setDanbooruOpen] = useState(false);
  const [poseWearOpen, setPoseWearOpen] = useState(false);

  useEffect(() => {
    try {
      localStorage.setItem(SCRATCH_STORAGE_KEY, JSON.stringify(scratch));
    } catch {
      /* ignore quota errors */
    }
  }, [scratch]);

  useEffect(() => {
    if (!reverseLaunch) return;
    setActiveReverseJob(null);
    setActiveReverseSource(reverseLaunch);
    setReverseOpen(true);
    onConsumeReverseLaunch?.();
  }, [reverseLaunch, onConsumeReverseLaunch]);

  useEffect(() => {
    if (!reverseReview) return;
    setActiveReverseSource(null);
    setActiveReverseJob(reverseReview);
    setReverseOpen(true);
    onConsumeReverseReview?.();
  }, [reverseReview, onConsumeReverseReview]);

  useEffect(() => {
    if (!llmLaunchAsset) return;
    setActiveLlmAsset(llmLaunchAsset);
    setLlmOpen(true);
    onConsumeLlmLaunchAsset?.();
  }, [llmLaunchAsset, onConsumeLlmLaunchAsset]);

  const targetLabel = targetField === 'positive' ? '正向提示词' : '负向提示词';

  const handleAppendTags = useCallback(
    (tags: string[]) => {
      setScratch((prev) => ({
        ...prev,
        [targetField]: appendTags(prev[targetField], tags),
      }));
      onToast?.(`已追加 ${tags.length} 条到${targetField === 'positive' ? '正向' : '负向'}提示词`, 'success');
    },
    [targetField, onToast],
  );

  const handleReplaceTags = useCallback(
    (tags: string[]) => {
      const nextText = tags.map((s) => s.trim()).filter(Boolean).join(', ');
      setScratch((prev) => ({ ...prev, [targetField]: nextText }));
      onToast?.(`已替换${targetField === 'positive' ? '正向' : '负向'}提示词`, 'success');
    },
    [targetField, onToast],
  );

  const handleReverseApply = useCallback(
    (text: string, mode: ReverseApplyMode): string | undefined => {
      const clean = text.trim();
      if (!clean) return '反推结果为空';
      setScratch((prev) => {
        const current = prev[targetField];
        const nextVal =
          mode === 'replace'
            ? clean
            : appendTags(current, [clean]);
        return { ...prev, [targetField]: nextVal };
      });
      onToast?.(
        mode === 'replace'
          ? `已将反推结果填入${targetLabel}`
          : `已将反推结果追加到${targetLabel}`,
        'success',
      );
      return undefined;
    },
    [targetField, targetLabel, onToast],
  );

  const handleLlmBackfill = useCallback(
    (payload: LlmBackfillPayload): boolean => {
      setScratch((prev) => {
        const next = { ...prev };
        if (payload.jsonText && payload.applyPositive) {
          next.positive = payload.jsonText;
          return next;
        }
        if (payload.applyPositive && typeof payload.positive === 'string') {
          next.positive =
            payload.mode === 'append'
              ? appendTags(prev.positive, [payload.positive])
              : payload.positive;
        }
        if (payload.applyNegative && typeof payload.negative === 'string') {
          next.negative =
            payload.mode === 'append'
              ? appendTags(prev.negative, [payload.negative])
              : payload.negative;
        }
        return next;
      });
      onToast?.('已回填到提示词工作台', 'success');
      return true;
    },
    [onToast],
  );

  const handleSaveFavorite = useCallback(
    async (positive: string, negative: string) => {
      const text = positive.trim() || negative.trim();
      if (!text) {
        onToast?.('没有可收藏的提示词内容', 'info');
        return;
      }
      try {
        await addPromptFavorite(text, 'LLM / 工作台收藏', text.slice(0, 32));
        onToast?.('已保存到提示词收藏', 'success');
      } catch (err) {
        onToast?.(err instanceof Error ? err.message : '收藏失败', 'error');
      }
    },
    [onToast],
  );

  async function copyField(field: 'positive' | 'negative') {
    const text = scratch[field].trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      window.setTimeout(() => setCopiedField(null), 1600);
      onToast?.(`已复制${field === 'positive' ? '正向' : '负向'}提示词`, 'success');
    } catch {
      onToast?.('剪贴板不可用，请手动复制', 'error');
    }
  }

  return (
    <div className={styles.stack}>
      <Card
        icon={<Sparkles size={17} strokeWidth={1.6} aria-hidden />}
        title="提示词工具箱"
      >
        <p className="muted small" style={{ marginTop: 0 }}>
          整合图像反推、LLM 提示词助手、词库 / Wildcard、Danbooru 搜索与姿势服装图鉴；结果汇总到下方草稿区，一键复制给原生 ComfyUI 使用。
        </p>
        <div className={styles.grid3} style={{ gap: '0.75rem' }}>
          <button
            type="button"
            className="button"
            style={{ justifyContent: 'flex-start', padding: '0.85rem 1rem', height: 'auto' }}
            onClick={() => {
              setActiveReverseJob(null);
              setActiveReverseSource(null);
              setReverseOpen(true);
            }}
          >
            <ScanText size={17} strokeWidth={1.7} aria-hidden />
            <span style={{ textAlign: 'left' }}>
              <strong style={{ display: 'block' }}>图像反推</strong>
              <small style={{ opacity: 0.85, fontWeight: 400 }}>WD14 / JoyCaption / Qwen-VL / HF / LLM 视觉</small>
            </span>
          </button>

          <button
            type="button"
            className="button secondary"
            style={{ justifyContent: 'flex-start', padding: '0.85rem 1rem', height: 'auto' }}
            onClick={() => {
              setActiveLlmAsset(null);
              setLlmOpen(true);
            }}
          >
            <Bot size={17} strokeWidth={1.7} aria-hidden />
            <span style={{ textAlign: 'left' }}>
              <strong style={{ display: 'block' }}>LLM 提示词助手</strong>
              <small className="muted" style={{ fontWeight: 400 }}>扩写、润色、结构化提示词与视觉参考</small>
            </span>
          </button>

          <button
            type="button"
            className="button secondary"
            style={{ justifyContent: 'flex-start', padding: '0.85rem 1rem', height: 'auto' }}
            onClick={() => setPromptLibTab('prompts')}
          >
            <BookOpen size={17} strokeWidth={1.7} aria-hidden />
            <span style={{ textAlign: 'left' }}>
              <strong style={{ display: 'block' }}>词库与 Wildcard</strong>
              <small className="muted" style={{ fontWeight: 400 }}>内置标签词库、个人收藏与随机卡组</small>
            </span>
          </button>

          <button
            type="button"
            className="button secondary"
            style={{ justifyContent: 'flex-start', padding: '0.85rem 1rem', height: 'auto' }}
            onClick={() => setDanbooruOpen(true)}
          >
            <Palette size={17} strokeWidth={1.7} aria-hidden />
            <span style={{ textAlign: 'left' }}>
              <strong style={{ display: 'block' }}>Danbooru 灵感搜索</strong>
              <small className="muted" style={{ fontWeight: 400 }}>按作品、画师、角色与画面标签提取词条</small>
            </span>
          </button>

          <button
            type="button"
            className="button secondary"
            style={{ justifyContent: 'flex-start', padding: '0.85rem 1rem', height: 'auto' }}
            onClick={() => setPoseWearOpen(true)}
          >
            <Layers size={17} strokeWidth={1.7} aria-hidden />
            <span style={{ textAlign: 'left' }}>
              <strong style={{ display: 'block' }}>姿势与服装图鉴</strong>
              <small className="muted" style={{ fontWeight: 400 }}>多槽位盲盒抽卡与可视化服装/构图选词</small>
            </span>
          </button>
        </div>
      </Card>

      <Card
        title="提示词工作草稿区"
        aside={
          <div className="actions" style={{ gap: '0.5rem', flexWrap: 'wrap' }}>
            <Segmented<'positive' | 'negative'>
              ariaLabel="默认写入槽位"
              value={targetField}
              onChange={setTargetField}
              options={[
                { value: 'positive', label: '写入正向' },
                { value: 'negative', label: '写入负向' },
              ]}
            />
            <Segmented<PromptDialect>
              ariaLabel="提示词风格"
              value={scratch.dialect}
              onChange={(dialect) => setScratch((prev) => ({ ...prev, dialect }))}
              options={[
                { value: 'anima', label: 'Booru 标签' },
                { value: 'natural', label: '自然语言' },
              ]}
            />
          </div>
        }
      >
        <div className={styles.stack}>
          <div className="field">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
              <label htmlFor="prompt-scratch-positive">
                <strong>正向提示词（Positive）</strong>
                {targetField === 'positive' && <span className="pill" style={{ marginLeft: '0.5rem' }}>当前写入目标</span>}
              </label>
              <div className="actions" style={{ gap: '0.35rem' }}>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!scratch.positive.trim()}
                  onClick={() => void copyField('positive')}
                >
                  {copiedField === 'positive' ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}
                  {copiedField === 'positive' ? '已复制' : '复制'}
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={!scratch.positive.trim()}
                  onClick={() => void handleSaveFavorite(scratch.positive, '')}
                >
                  收藏
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={!scratch.positive}
                  onClick={() => setScratch((prev) => ({ ...prev, positive: '' }))}
                >
                  <Trash2 size={13} aria-hidden />
                  清空
                </button>
              </div>
            </div>
            <textarea
              id="prompt-scratch-positive"
              rows={6}
              value={scratch.positive}
              onChange={(e) => setScratch((prev) => ({ ...prev, positive: e.target.value }))}
              placeholder="从上方打开图像反推、LLM 助手、词库、Danbooru 或姿势图鉴，结果会自动汇总到这里，也可直接编辑并复制到原生 ComfyUI。"
            />
          </div>

          <div className="field">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
              <label htmlFor="prompt-scratch-negative">
                <strong>负向提示词（Negative）</strong>
                {targetField === 'negative' && <span className="pill" style={{ marginLeft: '0.5rem' }}>当前写入目标</span>}
              </label>
              <div className="actions" style={{ gap: '0.35rem' }}>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!scratch.negative.trim()}
                  onClick={() => void copyField('negative')}
                >
                  {copiedField === 'negative' ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}
                  {copiedField === 'negative' ? '已复制' : '复制'}
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={!scratch.negative}
                  onClick={() => setScratch((prev) => ({ ...prev, negative: '' }))}
                >
                  <Trash2 size={13} aria-hidden />
                  清空
                </button>
              </div>
            </div>
            <textarea
              id="prompt-scratch-negative"
              rows={3}
              value={scratch.negative}
              onChange={(e) => setScratch((prev) => ({ ...prev, negative: e.target.value }))}
              placeholder="可选：负向提示词（lowres, bad anatomy, ...）"
            />
          </div>
        </div>
      </Card>

      {reverseOpen && (
        <ImageReverseModal
          projectId={projectId || 'default'}
          workflow={null}
          promptIsJson={false}
          realEnabled={realEnabled}
          initialProvider={provider}
          accounts={accounts}
          balances={balances}
          initialJob={activeReverseJob}
          initialSource={activeReverseSource}
          onJob={(job) => onJob?.(job)}
          onClose={() => {
            setReverseOpen(false);
            setActiveReverseJob(null);
            setActiveReverseSource(null);
          }}
          onApply={handleReverseApply}
        />
      )}

      <LlmPromptAssistantDrawer
        open={llmOpen}
        projectId={projectId}
        workflow={null}
        paramsSnapshot={{}}
        currentPrompt={scratch.positive}
        currentNegativePrompt={scratch.negative}
        isJsonWorkflow={false}
        gallery={gallery}
        initialAsset={activeLlmAsset}
        onClearInitialAsset={() => setActiveLlmAsset(null)}
        onBackfill={handleLlmBackfill}
        onSaveToPromptLibrary={(pos, neg) => void handleSaveFavorite(pos, neg)}
        onOpenSettings={onOpenSettings}
        onClose={() => {
          setLlmOpen(false);
          setActiveLlmAsset(null);
        }}
      />

      {promptLibTab && (
        <PromptLibraryModal
          targetLabel={targetLabel}
          initialTab={promptLibTab}
          initialDialect={scratch.dialect}
          gallery={gallery}
          onAppend={handleAppendTags}
          onReplace={handleReplaceTags}
          onClose={() => setPromptLibTab(null)}
          onToast={onToast}
        />
      )}

      {danbooruOpen && (
        <DanbooruModal
          targetLabel={targetLabel}
          initialDialect={scratch.dialect}
          onAppend={handleAppendTags}
          onReplace={handleReplaceTags}
          onClose={() => setDanbooruOpen(false)}
          onToast={onToast}
        />
      )}

      {poseWearOpen && (
        <PoseWearModal
          targetLabel={targetLabel}
          initialDialect={scratch.dialect}
          onAppend={handleAppendTags}
          onReplace={handleReplaceTags}
          onClose={() => setPoseWearOpen(false)}
          onToast={onToast}
        />
      )}
    </div>
  );
}
