import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Image as ImageIcon,
  Link2,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
  Unlink,
  Upload,
  X,
} from 'lucide-react';
import { apiMessage, getNativeOutputs, type NativeOutputAsset } from '../lib/gpu-api';
import {
  extractPlainComfyWorkflow,
  extractPng,
  MAX_IMAGE,
  parseWorkflowJson,
} from '../lib/png-workflow';
import type { WorkspaceWorkflowItem } from '../lib/native-workspace';
import {
  bindNativeWorkflowApi,
  fetchNativeWorkflowUrl,
  getNativeOutputWorkflow,
  isApiPromptGraph,
  isUiWorkflowGraph,
  nativeCoverAssetId,
  nativeWorkflowPrefKey,
  nativeWorkflowTitle,
  unbindNativeWorkflowApi,
} from '../lib/native-workflows-api';
import { summarizeExtractedWorkflow } from '../lib/workflow-summary';
import { WorkflowSourceDropzone } from './WorkflowSourceDropzone';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

type BindSourceTab = 'history' | 'upload' | 'existing';

function isPngAsset(asset: NativeOutputAsset): boolean {
  const mime = (asset.mime || '').toLowerCase();
  const name = (asset.filename || '').toLowerCase();
  return mime === 'image/png' || name.endsWith('.png');
}

export interface NativeWorkflowApiBindPanelProps {
  workflow: WorkspaceWorkflowItem;
  standaloneWarmups: WorkspaceWorkflowItem[];
  onlineAvailable: boolean;
  offlineWritable: boolean;
  lockReason?: string | null;
  onChanged: (message: string) => void;
  /** Optional cancel / close callback when rendered inside a standalone modal. */
  onCancel?: () => void;
}

export function NativeWorkflowApiBindPanel({
  workflow,
  standaloneWarmups,
  onlineAvailable,
  offlineWritable,
  lockReason,
  onChanged,
  onCancel,
}: NativeWorkflowApiBindPanelProps) {
  const [sourceTab, setSourceTab] = useState<BindSourceTab>('history');
  const sourceTabTouchedRef = useRef(false);

  // History PNG picker state
  const [historyScope, setHistoryScope] = useState<'own' | 'all'>('own');
  const scopeTouchedRef = useRef(false);
  const [historySearch, setHistorySearch] = useState('');
  const [debouncedHistorySearch, setDebouncedHistorySearch] = useState('');
  const [ownOutputs, setOwnOutputs] = useState<{ items: NativeOutputAsset[]; rawCount: number; total: number; hasMore: boolean }>({
    items: [],
    rawCount: 0,
    total: 0,
    hasMore: false,
  });
  const [allOutputs, setAllOutputs] = useState<{ items: NativeOutputAsset[]; rawCount: number; total: number; hasMore: boolean }>({
    items: [],
    rawCount: 0,
    total: 0,
    hasMore: false,
  });
  const [searchOutputs, setSearchOutputs] = useState<{ items: NativeOutputAsset[]; rawCount: number; total: number; hasMore: boolean }>({
    items: [],
    rawCount: 0,
    total: 0,
    hasMore: false,
  });
  const mountedRef = useRef(true);
  const extractSeqRef = useRef(0);
  const loadMoreSeqRef = useRef(0);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [searchingHistory, setSearchingHistory] = useState(false);
  const [loadingMoreHistory, setLoadingMoreHistory] = useState(false);
  const [selectedAsset, setSelectedAsset] = useState<NativeOutputAsset | null>(null);
  const [extractingAssetId, setExtractingAssetId] = useState('');
  const [extractedHistoryApi, setExtractedHistoryApi] = useState<{
    assetId: string;
    filename: string;
    graph: Record<string, unknown>;
    nodeCount: number;
    models: Array<{ roleLabel: string; name: string }>;
  } | null>(null);
  const [historyExtractError, setHistoryExtractError] = useState('');
  const [setCoverIfEmpty, setSetCoverIfEmpty] = useState(!workflow.cover_asset_id);

  // Upload / paste / URL state
  const [parsing, setParsing] = useState(false);
  const [parsedApi, setParsedApi] = useState<{
    graph: Record<string, unknown>;
    nodeCount: number;
    sourceLabel: string;
  } | null>(null);

  // Existing standalone warmup state
  const [selectedWarmupPath, setSelectedWarmupPath] = useState('');
  const [deleteWarmupOnUnbind, setDeleteWarmupOnUnbind] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const title = nativeWorkflowTitle(workflow);
  const currentWfKey = nativeWorkflowPrefKey(workflow);
  const canWriteDriveOrOnline = onlineAvailable || offlineWritable;
  const HISTORY_PAGE_SIZE = 36;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      extractSeqRef.current += 1;
      loadMoreSeqRef.current += 1;
    };
  }, []);

  // Reset transient selection when switching workflow in drawer
  useEffect(() => {
    extractSeqRef.current += 1;
    loadMoreSeqRef.current += 1;
    setSelectedAsset(null);
    setExtractingAssetId('');
    setExtractedHistoryApi(null);
    setHistoryExtractError('');
    setParsedApi(null);
    setSelectedWarmupPath('');
    setError('');
    setHistorySearch('');
    setDebouncedHistorySearch('');
    setSetCoverIfEmpty(!workflow.cover_asset_id);
    sourceTabTouchedRef.current = false;
    scopeTouchedRef.current = false;
  }, [workflow.id]);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedHistorySearch(historySearch.trim()), 200);
    return () => window.clearTimeout(timer);
  }, [historySearch]);

  useEffect(() => {
    const controller = new AbortController();
    let alive = true;
    setLoadingHistory(true);
    Promise.all([
      getNativeOutputs(
        { mediaType: 'image', workflowKey: currentWfKey, limit: HISTORY_PAGE_SIZE, offset: 0 },
        controller.signal,
      ).catch(() => null),
      getNativeOutputs(
        { mediaType: 'image', limit: HISTORY_PAGE_SIZE, offset: 0 },
        controller.signal,
      ).catch(() => null),
    ])
      .then(([ownPage, allPage]) => {
        if (!alive) return;
        const ownRaw = ownPage?.items || [];
        const allRaw = allPage?.items || [];
        const ownPngs = ownRaw.filter(isPngAsset);
        const allPngs = allRaw.filter(isPngAsset);
        const ownTotal = typeof ownPage?.total === 'number' ? ownPage.total : ownPngs.length;
        const allTotal = typeof allPage?.total === 'number' ? allPage.total : allPngs.length;
        setOwnOutputs({ items: ownPngs, rawCount: ownRaw.length, total: ownTotal, hasMore: Boolean(ownPage?.has_more) });
        setAllOutputs({ items: allPngs, rawCount: allRaw.length, total: allTotal, hasMore: Boolean(allPage?.has_more) });
        if (!scopeTouchedRef.current) {
          setHistoryScope(ownPngs.length > 0 || ownPage?.has_more ? 'own' : 'all');
        }
        if (!sourceTabTouchedRef.current) {
          setSourceTab(ownPngs.length > 0 || allPngs.length > 0 || Boolean(ownPage?.has_more || allPage?.has_more) ? 'history' : 'upload');
        }
      })
      .finally(() => {
        if (alive) setLoadingHistory(false);
      });
    return () => {
      alive = false;
      controller.abort();
    };
  }, [currentWfKey]);

  useEffect(() => {
    if (!debouncedHistorySearch) {
      setSearchingHistory(false);
      return;
    }
    const controller = new AbortController();
    let alive = true;
    setSearchingHistory(true);
    getNativeOutputs(
      {
        mediaType: 'image',
        workflowKey: historyScope === 'own' ? currentWfKey : '',
        q: debouncedHistorySearch,
        limit: HISTORY_PAGE_SIZE,
        offset: 0,
      },
      controller.signal,
    )
      .then((page) => {
        if (!alive) return;
        const rawItems = page.items || [];
        const pngs = rawItems.filter(isPngAsset);
        setSearchOutputs({
          items: pngs,
          rawCount: rawItems.length,
          total: typeof page.total === 'number' ? page.total : pngs.length,
          hasMore: Boolean(page.has_more),
        });
      })
      .catch(() => {
        if (alive) setSearchOutputs({ items: [], rawCount: 0, total: 0, hasMore: false });
      })
      .finally(() => {
        if (alive) setSearchingHistory(false);
      });
    return () => {
      alive = false;
      controller.abort();
    };
  }, [debouncedHistorySearch, historyScope, currentWfKey]);

  const activeHistoryState = debouncedHistorySearch
    ? searchOutputs
    : historyScope === 'own'
      ? ownOutputs
      : allOutputs;

  const historyItems = activeHistoryState.items;
  const activeHistoryRawCount = activeHistoryState.rawCount;
  const activeHistoryHasMore = activeHistoryState.hasMore;

  useEffect(() => {
    loadMoreSeqRef.current += 1;
    setLoadingMoreHistory(false);
  }, [historyScope, debouncedHistorySearch, currentWfKey]);

  async function handleLoadMoreHistory() {
    if (loadingMoreHistory || !activeHistoryHasMore) return;
    const seq = ++loadMoreSeqRef.current;
    const reqScope = historyScope;
    const reqSearch = debouncedHistorySearch;
    const reqWfKey = currentWfKey;
    setLoadingMoreHistory(true);
    try {
      const page = await getNativeOutputs({
        mediaType: 'image',
        workflowKey: reqScope === 'own' ? reqWfKey : '',
        q: reqSearch,
        limit: HISTORY_PAGE_SIZE,
        offset: activeHistoryRawCount,
      });
      if (!mountedRef.current || seq !== loadMoreSeqRef.current) return;
      const rawBatch = page.items || [];
      const nextItems = rawBatch.filter(isPngAsset);
      const nextHasMore = Boolean(page.has_more) && rawBatch.length > 0;
      const mergeUnique = (prev: NativeOutputAsset[], incoming: NativeOutputAsset[]) => {
        const seen = new Set(prev.map((a) => a.id));
        const merged = [...prev];
        for (const item of incoming) {
          if (!seen.has(item.id)) {
            seen.add(item.id);
            merged.push(item);
          }
        }
        return merged;
      };
      if (reqSearch) {
        setSearchOutputs((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          rawCount: prev.rawCount + rawBatch.length,
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: nextHasMore,
        }));
      } else if (reqScope === 'own') {
        setOwnOutputs((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          rawCount: prev.rawCount + rawBatch.length,
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: nextHasMore,
        }));
      } else {
        setAllOutputs((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          rawCount: prev.rawCount + rawBatch.length,
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: nextHasMore,
        }));
      }
    } catch {
      // Ignore transient pagination error; user can retry.
    } finally {
      if (mountedRef.current && seq === loadMoreSeqRef.current) {
        setLoadingMoreHistory(false);
      }
    }
  }

  async function handlePickHistoryAsset(asset: NativeOutputAsset) {
    if (extractingAssetId === asset.id) return;
    const seq = ++extractSeqRef.current;
    setSelectedAsset(asset);
    setExtractedHistoryApi(null);
    setHistoryExtractError('');
    setError('');
    setExtractingAssetId(asset.id);
    try {
      const res = await getNativeOutputWorkflow(asset.id);
      if (!mountedRef.current || seq !== extractSeqRef.current) return;
      if (!res.has_api_graph || !res.api_graph || !isApiPromptGraph(res.api_graph)) {
        setHistoryExtractError('该 PNG 图片中未包含可执行的 ComfyUI API Prompt 元数据，请换一张 ComfyUI 原图试试。');
        return;
      }
      const summary = summarizeExtractedWorkflow({
        prompt: res.api_graph,
        workflow: res.ui_graph || undefined,
        warnings: [],
        node_count: res.api_node_count || Object.keys(res.api_graph).length,
        node_types: [],
        model_files: [],
      });
      const modelList = summary.models
        .filter((m) => !m.inactive)
        .slice(0, 6)
        .map((m) => ({ roleLabel: m.roleLabel, name: m.name }));
      setExtractedHistoryApi({
        assetId: asset.id,
        filename: asset.filename || res.filename || asset.id,
        graph: res.api_graph,
        nodeCount: res.api_node_count || Object.keys(res.api_graph).length,
        models: modelList,
      });
    } catch (cause) {
      if (!mountedRef.current || seq !== extractSeqRef.current) return;
      setHistoryExtractError(apiMessage(cause));
    } finally {
      if (mountedRef.current && seq === extractSeqRef.current) {
        setExtractingAssetId('');
      }
    }
  }

  function applyApiPayload(
    wf: Record<string, unknown> | undefined,
    prompt: Record<string, unknown> | undefined,
    sourceLabel: string,
  ) {
    const candidate = (prompt && isApiPromptGraph(prompt) ? prompt : undefined)
      || (wf && !isUiWorkflowGraph(wf) && isApiPromptGraph(wf) ? wf : undefined);
    if (!candidate) {
      throw new Error('未检测到有效的 ComfyUI API Prompt 数据（请导入 Save (API Format) JSON 或 ComfyUI 出图 PNG）');
    }
    setParsedApi({
      graph: candidate,
      nodeCount: Object.keys(candidate).length,
      sourceLabel,
    });
    setError('');
  }

  async function handleSelectFile(file: File) {
    setParsing(true);
    setError('');
    try {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.png') || file.type === 'image/png') {
        if (file.size > MAX_IMAGE) throw new Error('PNG 图片超过 32 MiB 限制');
        const buf = await file.arrayBuffer();
        const extracted = await extractPng(new Uint8Array(buf));
        applyApiPayload(extracted.workflow, extracted.prompt, `PNG 原图 · ${file.name}`);
      } else {
        const text = await file.text();
        const { value } = parseWorkflowJson(text);
        if (!value || typeof value !== 'object' || Array.isArray(value)) {
          throw new Error('JSON 根节点必须是对象');
        }
        const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>, { fileSize: file.size });
        applyApiPayload(extracted.workflow, extracted.prompt, `JSON 文件 · ${file.name}`);
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setParsing(false);
    }
  }

  async function handleSubmitUrl(url: string): Promise<boolean> {
    setParsing(true);
    setError('');
    try {
      const res = await fetchNativeWorkflowUrl(url.trim());
      applyApiPayload(res.ui_graph || res.workflow || undefined, res.api_graph || undefined, `URL · ${res.source_host || 'HTTPS'}`);
      return true;
    } catch (cause) {
      setError(apiMessage(cause));
      return false;
    } finally {
      setParsing(false);
    }
  }

  async function handleSubmitPaste(text: string): Promise<boolean> {
    setParsing(true);
    setError('');
    try {
      const { value } = parseWorkflowJson(text);
      if (!value || typeof value !== 'object' || Array.isArray(value)) {
        throw new Error('粘贴的内容不是有效的 JSON 对象');
      }
      const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>);
      applyApiPayload(extracted.workflow, extracted.prompt, '剪贴板 API JSON');
      return true;
    } catch (cause) {
      setError(apiMessage(cause));
      return false;
    } finally {
      setParsing(false);
    }
  }

  async function handleBindFromHistory() {
    if (!extractedHistoryApi || busy) return;
    setBusy(true);
    setError('');
    try {
      const shouldSetCover = !workflow.cover_asset_id && setCoverIfEmpty;
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        api_workflow: extractedHistoryApi.graph,
        cover_asset_id: shouldSetCover ? nativeCoverAssetId(extractedHistoryApi.assetId) : undefined,
        set_cover_if_empty: shouldSetCover,
      });
      const coverNote = res.cover_assigned ? '，并已将该图设为封面' : '';
      onChanged(`已从历史作品提取并绑定 API 到「${title}」（${res.bound_api_path}）${coverNote}`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleBindUploaded() {
    if (!parsedApi || busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        api_workflow: parsedApi.graph,
      });
      onChanged(`已为「${title}」绑定 API 工作流（${res.bound_api_path}，已备份至 Drive 并本地缓存）`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleBindExisting() {
    if (!selectedWarmupPath || busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        warmup_path: selectedWarmupPath,
      });
      onChanged(`已将「${res.bound_api_path}」绑定到「${title}」`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleBindCaptured() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        use_captured: true,
      });
      onChanged(`已同步画布最近运行生成的 API 并绑定到「${title}」（${res.bound_api_path}）`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleUnbind() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await unbindNativeWorkflowApi(workflow.path, deleteWarmupOnUnbind);
      const note = res.deleted_warmup_file ? '并移除了对应 Drive 文件' : '（Drive 备份文件已保留为独立纯 API 条目）';
      onChanged(`已解除「${title}」的 API 绑定${note}`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  const showPrimaryAction = useMemo(() => {
    if (sourceTab === 'history') return Boolean(extractedHistoryApi);
    if (sourceTab === 'upload') return Boolean(parsedApi);
    return Boolean(selectedWarmupPath);
  }, [sourceTab, extractedHistoryApi, parsedApi, selectedWarmupPath]);

  return (
    <div style={{ display: 'grid', gap: 12 }}>
      {/* Current binding summary */}
      {workflow.bound_api_path ? (
        <div className={orgStyles.coverPreviewRow} style={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }}>
          <div style={{ display: 'grid', gap: 4, minWidth: 0, flex: '1 1 220px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <strong style={{ fontSize: '0.86rem' }}>当前已绑定 API</strong>
              <span className={orgStyles.miniBadge} data-tone="active">
                {workflow.bound_api_exists ? 'Drive 备份 + 本地缓存' : '需重新同步'}
              </span>
              {typeof workflow.bound_api_node_count === 'number' && (
                <span className={orgStyles.miniBadge}>{workflow.bound_api_node_count} 节点</span>
              )}
              {workflow.bound_api_stale && (
                <span
                  className={orgStyles.miniBadge}
                  style={{ borderColor: 'var(--warn, #d97706)', color: 'var(--warn, #d97706)' }}
                >
                  <AlertTriangle size={10} aria-hidden />画布已更新，建议重新绑定
                </span>
              )}
            </div>
            <span className="muted small" style={{ fontFamily: 'ui-monospace, monospace' }}>
              warmup/{workflow.bound_api_path}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            {offlineWritable && (
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontSize: '0.76rem', cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={deleteWarmupOnUnbind}
                  onChange={(e) => setDeleteWarmupOnUnbind(e.target.checked)}
                />
                同时移至回收站
              </label>
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={busy}
              onClick={() => void handleUnbind()}
            >
              <Unlink size={13} aria-hidden />解除绑定
            </button>
          </div>
        </div>
      ) : (
        <p className="muted small" style={{ margin: 0 }}>
          为此画布工作流绑定可执行 API Prompt 后，即可直接在「创作」页通过表单出图，或一键导出为酒馆模板。可直接从历史出图 PNG 提取，无需本地另存文件。
        </p>
      )}

      {/* Captured canvas run API quick-sync */}
      {workflow.canvas_captured_api_available && (
        <div
          className="status"
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            flexWrap: 'wrap',
          }}
        >
          <div style={{ display: 'grid', gap: 2 }}>
            <strong style={{ fontSize: '0.84rem', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <Sparkles size={14} aria-hidden />
              发现画布最近一次运行的 API 记录
            </strong>
            <span className="muted small">
              在原生 ComfyUI 运行该画布时已自动捕获编译后的 API Prompt，可一键同步并绑定。
            </span>
          </div>
          <button
            type="button"
            className="button small"
            disabled={busy || !canWriteDriveOrOnline}
            title={!canWriteDriveOrOnline ? (lockReason || '当前不可写 Drive') : undefined}
            onClick={() => void handleBindCaptured()}
          >
            {busy ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <RefreshCw size={13} aria-hidden />}
            一键同步绑定
          </button>
        </div>
      )}

      {/* Source selector tabs */}
      <div className={orgStyles.viewToggle} role="tablist" aria-label="API 来源" style={{ alignSelf: 'flex-start' }}>
        <button
          type="button"
          role="tab"
          aria-selected={sourceTab === 'history'}
          data-active={sourceTab === 'history'}
          onClick={() => {
            sourceTabTouchedRef.current = true;
            setSourceTab('history');
            setError('');
          }}
        >
          <ImageIcon size={13} aria-hidden />
          从历史作品提取
          {ownOutputs.items.length > 0 ? ` (${ownOutputs.total})` : ''}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={sourceTab === 'upload'}
          data-active={sourceTab === 'upload'}
          onClick={() => {
            sourceTabTouchedRef.current = true;
            setSourceTab('upload');
            setError('');
          }}
        >
          <Upload size={13} aria-hidden />
          上传 / 粘贴 API 或 PNG
        </button>
        {standaloneWarmups.length > 0 && (
          <button
            type="button"
            role="tab"
            aria-selected={sourceTab === 'existing'}
            data-active={sourceTab === 'existing'}
            onClick={() => {
              sourceTabTouchedRef.current = true;
              setSourceTab('existing');
              setError('');
            }}
          >
            <Link2 size={13} aria-hidden />
            已有纯 API ({standaloneWarmups.length})
          </button>
        )}
      </div>

      {/* Tab 1: Extract from Drive history PNG outputs */}
      {sourceTab === 'history' && (
        <div style={{ display: 'grid', gap: 10 }}>
          <div className={orgStyles.coverScopeBar}>
            <span className="muted small">
              选择任意含 ComfyUI 元数据的历史 PNG 原图，自动提取其中的 API Prompt
            </span>
            {!loadingHistory && (ownOutputs.items.length > 0 || allOutputs.items.length > 0) && (
              <div className={orgStyles.coverScopeSegmented} role="tablist" aria-label="历史作品范围">
                <button
                  type="button"
                  role="tab"
                  aria-selected={historyScope === 'own'}
                  data-active={historyScope === 'own'}
                  onClick={() => {
                    scopeTouchedRef.current = true;
                    setHistoryScope('own');
                  }}
                >
                  本工作流 <span className={orgStyles.coverScopeCount}>{ownOutputs.total}</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={historyScope === 'all'}
                  data-active={historyScope === 'all'}
                  onClick={() => {
                    scopeTouchedRef.current = true;
                    setHistoryScope('all');
                  }}
                >
                  全部 <span className={orgStyles.coverScopeCount}>{allOutputs.total}</span>
                </button>
              </div>
            )}
          </div>

          {loadingHistory ? (
            <p className="muted small" style={{ margin: 0 }}>
              <Loader2 size={13} className={styles.spin} aria-hidden /> 正在读取 Drive 历史出图…
            </p>
          ) : allOutputs.items.length === 0 && ownOutputs.items.length === 0 && !allOutputs.hasMore && !ownOutputs.hasMore ? (
            <div className="status">
              原生作品库中暂无 PNG 历史出图；请切换到「上传 / 粘贴 API 或 PNG」，或先在原生 ComfyUI 中生成一张 PNG 图。
            </div>
          ) : (
            <>
              <div className={orgStyles.searchWrap} style={{ flex: 'none' }}>
                <Search size={14} className={orgStyles.searchIcon} aria-hidden />
                <input
                  type="text"
                  className={orgStyles.searchInput}
                  placeholder="按文件名筛选历史 PNG 出图…"
                  value={historySearch}
                  onChange={(e) => setHistorySearch(e.target.value)}
                />
                {historySearch && (
                  <button
                    type="button"
                    className={orgStyles.searchClear}
                    aria-label="清空"
                    onClick={() => setHistorySearch('')}
                  >
                    <X size={13} aria-hidden />
                  </button>
                )}
              </div>

              {searchingHistory ? (
                <p className="muted small" style={{ margin: 0 }}>筛选中…</p>
              ) : historyItems.length > 0 ? (
                <div className={orgStyles.coverPickerScroll} style={{ maxHeight: 230 }}>
                  <div className={orgStyles.coverPickerGrid}>
                    {historyItems.map((asset) => {
                      const isSelected = selectedAsset?.id === asset.id;
                      const isExtracting = extractingAssetId === asset.id;
                      return (
                        <button
                          key={asset.id}
                          type="button"
                          className={orgStyles.coverPickThumb}
                          data-active={isSelected}
                          aria-pressed={isSelected}
                          title={asset.filename || asset.id}
                          onClick={() => void handlePickHistoryAsset(asset)}
                        >
                          <img src={asset.thumbnail_url || asset.content_url} alt="" loading="lazy" />
                          <span className={orgStyles.historyThumbBadge}>PNG</span>
                          {isExtracting ? (
                            <span className={orgStyles.coverPickCheck} aria-hidden>
                              <Loader2 size={12} className={styles.spin} />
                            </span>
                          ) : isSelected ? (
                            <span className={orgStyles.coverPickCheck} aria-hidden>
                              <Check size={12} strokeWidth={2.6} />
                            </span>
                          ) : null}
                        </button>
                      );
                    })}
                  </div>
                  {activeHistoryHasMore && (
                    <div className={orgStyles.coverLoadMoreRow}>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={loadingMoreHistory}
                        onClick={() => void handleLoadMoreHistory()}
                      >
                        {loadingMoreHistory ? (
                          <><Loader2 size={13} className={styles.spin} aria-hidden />加载中…</>
                        ) : (
                          `加载更多（已显示 ${historyItems.length} 张 PNG）`
                        )}
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <p className="muted small" style={{ margin: 0 }}>
                    {activeHistoryHasMore
                      ? '当前页未命中 PNG 图片，可继续向后加载更多历史出图。'
                      : historyScope === 'own' && !debouncedHistorySearch
                        ? '暂未发现归属到本工作流的历史 PNG，可切换右上角「全部」查找，或先在工作流页「更多 → 补全封面」扫描历史归属。'
                        : '没有匹配的 PNG 历史图片。'}
                  </p>
                  {activeHistoryHasMore && (
                    <div className={orgStyles.coverLoadMoreRow}>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={loadingMoreHistory}
                        onClick={() => void handleLoadMoreHistory()}
                      >
                        {loadingMoreHistory ? (
                          <><Loader2 size={13} className={styles.spin} aria-hidden />加载中…</>
                        ) : (
                          '继续向后扫描 PNG'
                        )}
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Selected asset extraction preview */}
              {selectedAsset && (
                <div className={orgStyles.historyExtractCard}>
                  <div className={orgStyles.historyExtractHeader}>
                    <div className={`${orgStyles.coverBox} ${orgStyles.coverBoxSm}`}>
                      <img src={selectedAsset.thumbnail_url || selectedAsset.content_url} alt="" />
                    </div>
                    <div className={orgStyles.historyExtractMeta}>
                      <strong
                        style={{
                          fontSize: '0.84rem',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                        title={selectedAsset.filename || selectedAsset.id}
                      >
                        {selectedAsset.filename || selectedAsset.id}
                      </strong>
                      {extractingAssetId === selectedAsset.id ? (
                        <span className="muted small" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <Loader2 size={12} className={styles.spin} aria-hidden />
                          正在快速读取 PNG 元数据…
                        </span>
                      ) : extractedHistoryApi ? (
                        <div className={orgStyles.wfMetaLine}>
                          <span className={orgStyles.miniBadge} data-tone="active">API Prompt 有效</span>
                          <span className={orgStyles.miniBadge}>{extractedHistoryApi.nodeCount} 节点</span>
                        </div>
                      ) : historyExtractError ? (
                        <span className="small" style={{ color: 'var(--danger, #dc2626)' }}>
                          {historyExtractError}
                        </span>
                      ) : null}
                    </div>
                  </div>

                  {extractedHistoryApi && extractedHistoryApi.models.length > 0 && (
                    <div className={orgStyles.wfMetaLine}>
                      {extractedHistoryApi.models.map((m, idx) => (
                        <span key={`${m.roleLabel}-${m.name}-${idx}`} className={orgStyles.miniBadge} title={m.name}>
                          {m.roleLabel}: {m.name}
                        </span>
                      ))}
                    </div>
                  )}

                  {extractedHistoryApi && !workflow.cover_asset_id && (
                    <label className={orgStyles.coverCheckboxRow}>
                      <input
                        type="checkbox"
                        checked={setCoverIfEmpty}
                        onChange={(e) => setSetCoverIfEmpty(e.target.checked)}
                      />
                      当前工作流暂无封面，同时将此图设为工作流封面
                    </label>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* Tab 2: Upload / paste / URL */}
      {sourceTab === 'upload' && (
        !parsedApi ? (
          <WorkflowSourceDropzone
            description="拖入/选择 Save (API Format) .json、含 prompt 的出图 .png、粘贴 API JSON 或输入链接"
            busy={parsing}
            busyLabel="正在解析 API Prompt…"
            onSelectFile={handleSelectFile}
            onSubmitUrl={handleSubmitUrl}
            onSubmitPaste={handleSubmitPaste}
            onClearError={() => setError('')}
          />
        ) : (
          <div className={orgStyles.coverPreviewRow} style={{ justifyContent: 'space-between', alignItems: 'center' }}>
            <div style={{ display: 'grid', gap: 4 }}>
              <strong style={{ fontSize: '0.86rem' }}>{parsedApi.sourceLabel}</strong>
              <div style={{ display: 'flex', gap: 6 }}>
                <span className={orgStyles.miniBadge} data-tone="active">API Prompt 有效</span>
                <span className={orgStyles.miniBadge}>{parsedApi.nodeCount} 节点</span>
              </div>
            </div>
            <button
              type="button"
              className="button ghost small"
              disabled={busy}
              onClick={() => setParsedApi(null)}
            >
              重选来源
            </button>
          </div>
        )
      )}

      {/* Tab 3: Bind existing standalone warmup API */}
      {sourceTab === 'existing' && (
        <div className={orgStyles.listStack} style={{ maxHeight: 240, overflowY: 'auto' }}>
          {standaloneWarmups.map((w) => {
            const selected = selectedWarmupPath === w.path;
            return (
              <button
                key={w.path}
                type="button"
                className={orgStyles.wfTile}
                data-on={selected}
                style={{ textAlign: 'left', cursor: 'pointer' }}
                onClick={() => setSelectedWarmupPath(w.path)}
              >
                <div className={orgStyles.wfTileRow} style={{ alignItems: 'center' }}>
                  <div className={orgStyles.wfInfo}>
                    <span className={orgStyles.wfTitle}>{nativeWorkflowTitle(w)}</span>
                    <span className={orgStyles.wfKeyLine}>{w.path} · {w.node_count} 节点</span>
                  </div>
                  {selected && <Check size={15} aria-hidden />}
                </div>
              </button>
            );
          })}
        </div>
      )}

      {!canWriteDriveOrOnline && sourceTab !== 'existing' && (
        <p className="muted small" style={{ margin: 0 }}>
          {lockReason || '当前实例处于过渡状态，暂无法写入新 API 文件；请等待就绪或切换绑定已有纯 API。'}
        </p>
      )}
      {error && <p className="status error" role="alert" style={{ margin: 0 }}>{error}</p>}

      {(onCancel || showPrimaryAction) && (
        <div className="actions" style={{ justifyContent: 'flex-end', paddingTop: 2 }}>
          {onCancel && (
            <button type="button" className="button secondary" disabled={busy} onClick={onCancel}>
              关闭
            </button>
          )}
          {sourceTab === 'history' && extractedHistoryApi && (
            <button
              type="button"
              className="button"
              disabled={busy || !canWriteDriveOrOnline}
              onClick={() => void handleBindFromHistory()}
            >
              {busy ? <><Loader2 size={14} className={styles.spin} aria-hidden />保存中…</> : '保存并绑定 API'}
            </button>
          )}
          {sourceTab === 'upload' && parsedApi && (
            <button
              type="button"
              className="button"
              disabled={busy || !canWriteDriveOrOnline}
              onClick={() => void handleBindUploaded()}
            >
              {busy ? <><Loader2 size={14} className={styles.spin} aria-hidden />保存中…</> : '保存并绑定 API'}
            </button>
          )}
          {sourceTab === 'existing' && (
            <button
              type="button"
              className="button"
              disabled={busy || !selectedWarmupPath}
              onClick={() => void handleBindExisting()}
            >
              {busy ? <><Loader2 size={14} className={styles.spin} aria-hidden />绑定中…</> : '确认绑定'}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
