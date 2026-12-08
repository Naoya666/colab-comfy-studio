import { useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Code2,
  ListTree,
  Maximize2,
  Minimize2,
  Plus,
  RotateCcw,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import {
  defaultValueFromSchema,
  inferSchemaFromValue,
  parseJsonPrompt,
  pruneEmptyJson,
  schemaOptions,
  schemaProperties,
  stripMarkdownJsonFence,
  structuredCloneSafe,
  tryParseJsonContainer,
  type JsonSchemaNode,
} from '../lib/json-prompt';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from '../gpu.module.css';

interface JsonPromptEditorProps {
  id?: string;
  ariaLabel?: string;
  value: string;
  onChange: (nextValue: string) => void;
  schema?: JsonSchemaNode | null;
  defaultExample?: unknown;
  disabled?: boolean;
  compact?: boolean;
  allowEmpty?: boolean;
  placeholder?: string;
  onSubmitShortcut?: () => void;
}

type FieldAddKind = 'string' | 'string_array' | 'object' | 'object_array';

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v));
}

function defaultObjectItem(itemSchema?: JsonSchemaNode | null, existingItems?: unknown[]): Record<string, unknown> {
  if (itemSchema) {
    const val = defaultValueFromSchema(itemSchema);
    if (isPlainObject(val) && Object.keys(val).length > 0) return val;
  }
  const sample = (existingItems || []).find((item) => isPlainObject(item)) as Record<string, unknown> | undefined;
  if (sample) {
    const template: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(sample)) {
      template[k] = typeof v === 'boolean' ? false : typeof v === 'number' ? 0 : Array.isArray(v) ? [] : '';
    }
    return template;
  }
  return { label: '', caption: '' };
}

function newValueForKind(kind: FieldAddKind): unknown {
  if (kind === 'string_array') return [];
  if (kind === 'object') return {};
  if (kind === 'object_array') return [{ label: '', caption: '' }];
  return '';
}

function StringArrayField({
  items,
  disabled,
  placeholder,
  onChange,
}: {
  items: string[];
  disabled?: boolean;
  placeholder?: string;
  onChange: (next: string[]) => void;
}) {
  const [draft, setDraft] = useState('');

  function addItem() {
    const clean = draft.trim();
    if (!clean) return;
    if (!items.some((item) => item.trim().toLowerCase() === clean.toLowerCase())) {
      onChange([...items, clean]);
    }
    setDraft('');
  }

  return (
    <div className={styles.jsonTagsWrap}>
      {items.length > 0 && (
        <div className={styles.jsonTagList}>
          {items.map((tag, index) => (
            <span key={`${tag}-${index}`} className={styles.jsonTagChip}>
              <span>{tag}</span>
              <button
                type="button"
                className={styles.jsonTagRemove}
                aria-label={`移除 ${tag}`}
                disabled={disabled}
                onClick={() => onChange(items.filter((_, idx) => idx !== index))}
              >
                <X size={12} aria-hidden />
              </button>
            </span>
          ))}
        </div>
      )}
      <div className={styles.jsonTagInputRow}>
        <input
          type="text"
          value={draft}
          disabled={disabled}
          placeholder={placeholder || '输入标签后按回车添加…'}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              addItem();
            }
          }}
        />
        <button
          type="button"
          className="button secondary small"
          disabled={disabled || !draft.trim()}
          onClick={addItem}
        >
          <Plus size={13} aria-hidden />添加
        </button>
      </div>
    </div>
  );
}

export function JsonPromptEditor({
  id,
  ariaLabel = '结构化 JSON 提示词',
  value,
  onChange,
  schema,
  defaultExample,
  disabled = false,
  compact = false,
  allowEmpty = false,
  placeholder,
  onSubmitShortcut,
}: JsonPromptEditorProps) {
  const [view, setView] = useState<'form' | 'source'>('form');
  const [fullscreen, setFullscreen] = useState(false);
  const [addingPath, setAddingPath] = useState<string | null>(null);
  const [newKeyName, setNewKeyName] = useState('');
  const [newKeyKind, setNewKeyKind] = useState<FieldAddKind>('string');

  useBodyScrollLock(fullscreen);

  const parsedResult = useMemo(
    () => parseJsonPrompt(value, { allowEmpty }),
    [value, allowEmpty],
  );

  const defaultContainer = useMemo(() => {
    if (defaultExample !== undefined && defaultExample !== null && defaultExample !== '') {
      const parsed = tryParseJsonContainer(defaultExample);
      if (parsed) return parsed;
    }
    if (schema) {
      const built = defaultValueFromSchema(schema);
      if (isPlainObject(built) || Array.isArray(built)) return built;
    }
    return null;
  }, [defaultExample, schema]);

  const effectiveSchema = useMemo<JsonSchemaNode>(() => {
    if (schema && (Object.keys(schemaProperties(schema)).length > 0 || schema.type)) {
      return schema;
    }
    const baseObj = parsedResult.ok && isPlainObject(parsedResult.value) && Object.keys(parsedResult.value).length > 0
      ? parsedResult.value
      : (isPlainObject(defaultContainer) ? defaultContainer : {});
    if (isPlainObject(defaultContainer) && parsedResult.ok && isPlainObject(parsedResult.value)) {
      return inferSchemaFromValue({ ...defaultContainer, ...parsedResult.value });
    }
    return inferSchemaFromValue(baseObj);
  }, [schema, parsedResult, defaultContainer]);

  // If current text has syntax error, automatically show source view so user can fix it.
  const activeView: 'form' | 'source' = !parsedResult.ok || Array.isArray(parsedResult.value) ? 'source' : view;
  const currentObject: Record<string, unknown> = useMemo(() => {
    if (parsedResult.ok && isPlainObject(parsedResult.value)) {
      return parsedResult.value;
    }
    return {};
  }, [parsedResult]);

  function emitObject(nextObj: Record<string, unknown>) {
    if (allowEmpty) {
      const pruned = pruneEmptyJson(nextObj);
      if (isPlainObject(pruned) && Object.keys(pruned).length === 0) {
        onChange('');
        return;
      }
    }
    onChange(JSON.stringify(nextObj, null, 2));
  }

  function handleFormat() {
    const cleaned = stripMarkdownJsonFence(value);
    const parsed = parseJsonPrompt(cleaned, { allowEmpty });
    if (parsed.ok) {
      onChange(JSON.stringify(parsed.value, null, 2));
    }
  }

  function handleMinify() {
    const cleaned = stripMarkdownJsonFence(value);
    const parsed = parseJsonPrompt(cleaned, { allowEmpty });
    if (parsed.ok) {
      onChange(JSON.stringify(parsed.value));
    }
  }

  function handleResetDefault() {
    if (defaultContainer) {
      onChange(JSON.stringify(defaultContainer, null, 2));
    }
  }

  function handleSourcePaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const text = e.clipboardData?.getData('text/plain');
    if (!text) return;
    const stripped = stripMarkdownJsonFence(text);
    if (stripped !== text.trim()) {
      const parsed = parseJsonPrompt(stripped);
      if (parsed.ok) {
        e.preventDefault();
        onChange(JSON.stringify(parsed.value, null, 2));
      }
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement | HTMLInputElement>) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !disabled && onSubmitShortcut) {
      e.preventDefault();
      onSubmitShortcut();
    }
  }

  function renderFieldNode(
    key: string,
    fieldVal: unknown,
    fieldSchema: JsonSchemaNode | undefined,
    onUpdate: (next: unknown) => void,
    onRemove?: () => void,
    pathId = key,
    depth = 0,
  ) {
    const inferred = fieldSchema || inferSchemaFromValue(fieldVal, key);
    const label = inferred.label || key;
    const showKeyBadge = Boolean(inferred.label && inferred.label !== key);
    const propsMap = schemaProperties(inferred);
    const options = schemaOptions(inferred);

    const isObj = inferred.type === 'object'
      || Object.keys(propsMap).length > 0
      || isPlainObject(fieldVal);

    const isArr = !isObj && (inferred.type === 'array' || Array.isArray(fieldVal));
    const isObjArray = isArr && (
      inferred.items?.type === 'object'
      || Object.keys(schemaProperties(inferred.items)).length > 0
      || (Array.isArray(fieldVal) && fieldVal.some((item) => isPlainObject(item)))
    );

    if (isObj) {
      const objVal = isPlainObject(fieldVal) ? fieldVal : {};
      const declaredKeys = Object.keys(propsMap);
      const extraKeys = Object.keys(objVal).filter((k) => !declaredKeys.includes(k));
      const allKeys = [...declaredKeys, ...extraKeys];
      const filledCount = allKeys.filter((k) => {
        const v = objVal[k];
        if (typeof v === 'string') return v.trim().length > 0;
        if (Array.isArray(v)) return v.length > 0;
        if (isPlainObject(v)) return Object.keys(v).length > 0;
        return v !== null && v !== undefined;
      }).length;

      return (
        <details
          key={pathId}
          className={styles.jsonGroup}
          open={!compact && !inferred.collapsed && depth < 1}
        >
          <summary className={styles.jsonGroupSummary}>
            <span className={styles.jsonGroupTitle}>
              <strong>{label}</strong>
              {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
              <span className="pill">{filledCount}/{allKeys.length}</span>
            </span>
            {onRemove && (
              <button
                type="button"
                className={styles.jsonIconBtn}
                aria-label={`删除字段 ${label}`}
                disabled={disabled}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onRemove();
                }}
              >
                <Trash2 size={13} aria-hidden />
              </button>
            )}
          </summary>
          <div className={styles.jsonGroupBody}>
            {inferred.description && <p className="muted small">{inferred.description}</p>}
            {allKeys.map((childKey) => {
              const childSchema = propsMap[childKey];
              const isExtra = !childSchema;
              return renderFieldNode(
                childKey,
                objVal[childKey],
                childSchema,
                (nextChild) => {
                  const nextObj = { ...objVal, [childKey]: nextChild };
                  onUpdate(nextObj);
                },
                isExtra
                  ? () => {
                      const nextObj = { ...objVal };
                      delete nextObj[childKey];
                      onUpdate(nextObj);
                    }
                  : undefined,
                `${pathId}.${childKey}`,
                depth + 1,
              );
            })}
            {renderAddFieldControl(pathId, objVal, onUpdate)}
          </div>
        </details>
      );
    }

    if (isObjArray) {
      const list = Array.isArray(fieldVal) ? fieldVal : [];
      const itemSchema = inferred.items;
      const itemProps = schemaProperties(itemSchema);
      const presets = inferred.item_presets || [];

      const updateItem = (idx: number, nextItem: Record<string, unknown>) => {
        const nextList = list.map((it, i) => (i === idx ? nextItem : it));
        onUpdate(nextList);
      };
      const moveItem = (idx: number, delta: -1 | 1) => {
        const target = idx + delta;
        if (target < 0 || target >= list.length) return;
        const nextList = [...list];
        [nextList[idx], nextList[target]] = [nextList[target], nextList[idx]];
        onUpdate(nextList);
      };
      const removeItem = (idx: number) => {
        onUpdate(list.filter((_, i) => i !== idx));
      };
      const addItem = (presetValue?: Record<string, unknown>) => {
        const template = presetValue
          ? structuredCloneSafe(presetValue)
          : defaultObjectItem(itemSchema, list);
        onUpdate([...list, template]);
      };

      return (
        <details
          key={pathId}
          className={styles.jsonGroup}
          open={!compact && !inferred.collapsed}
        >
          <summary className={styles.jsonGroupSummary}>
            <span className={styles.jsonGroupTitle}>
              <strong>{label}</strong>
              {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
              <span className="pill">{list.length} 项</span>
            </span>
            {onRemove && (
              <button
                type="button"
                className={styles.jsonIconBtn}
                aria-label={`删除字段 ${label}`}
                disabled={disabled}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onRemove();
                }}
              >
                <Trash2 size={13} aria-hidden />
              </button>
            )}
          </summary>
          <div className={styles.jsonGroupBody}>
            {inferred.description && <p className="muted small">{inferred.description}</p>}
            {list.map((rawItem, idx) => {
              const itemObj: Record<string, unknown> = isPlainObject(rawItem) ? rawItem : { value: rawItem };
              const itemKeys = [
                ...Object.keys(itemProps),
                ...Object.keys(itemObj).filter((k) => !(k in itemProps)),
              ];
              const badgeTitle = typeof itemObj.label === 'string' && itemObj.label.trim()
                ? `#${idx + 1} · ${itemObj.label.trim()}`
                : `#${idx + 1}`;
              return (
                <div key={`${pathId}[${idx}]`} className={styles.jsonItemCard}>
                  <div className={styles.jsonItemCardHead}>
                    <strong className={styles.jsonItemCardTitle}>{badgeTitle}</strong>
                    <div className={styles.jsonItemCardActions}>
                      <button
                        type="button"
                        className={styles.jsonIconBtn}
                        aria-label="上移条目"
                        disabled={disabled || idx === 0}
                        onClick={() => moveItem(idx, -1)}
                      >
                        <ArrowUp size={13} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className={styles.jsonIconBtn}
                        aria-label="下移条目"
                        disabled={disabled || idx === list.length - 1}
                        onClick={() => moveItem(idx, 1)}
                      >
                        <ArrowDown size={13} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className={styles.jsonIconBtn}
                        aria-label="删除条目"
                        disabled={disabled}
                        onClick={() => removeItem(idx)}
                      >
                        <Trash2 size={13} aria-hidden />
                      </button>
                    </div>
                  </div>
                  <div className={styles.jsonItemCardBody}>
                    {itemKeys.map((ik) => renderFieldNode(
                      ik,
                      itemObj[ik],
                      itemProps[ik],
                      (nextVal) => updateItem(idx, { ...itemObj, [ik]: nextVal }),
                      !(ik in itemProps) && itemKeys.length > 1
                        ? () => {
                            const nextObj = { ...itemObj };
                            delete nextObj[ik];
                            updateItem(idx, nextObj);
                          }
                        : undefined,
                      `${pathId}[${idx}].${ik}`,
                      depth + 2,
                    ))}
                  </div>
                </div>
              );
            })}
            <div className={styles.jsonArrayFooter}>
              <button
                type="button"
                className="button secondary small"
                disabled={disabled}
                onClick={() => addItem()}
              >
                <Plus size={13} aria-hidden />添加条目
              </button>
              {presets.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className={styles.jsonMiniBtn}
                  disabled={disabled}
                  onClick={() => addItem(preset.value)}
                >
                  + {preset.label}
                </button>
              ))}
            </div>
          </div>
        </details>
      );
    }

    if (isArr) {
      const strList = Array.isArray(fieldVal)
        ? fieldVal.map((item) => (typeof item === 'string' ? item : JSON.stringify(item)))
        : [];
      return (
        <div key={pathId} className={styles.jsonField}>
          <div className={styles.jsonFieldHead}>
            <label>
              {label}
              {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
            </label>
            {onRemove && (
              <button
                type="button"
                className={styles.jsonIconBtn}
                aria-label={`删除字段 ${label}`}
                disabled={disabled}
                onClick={onRemove}
              >
                <Trash2 size={13} aria-hidden />
              </button>
            )}
          </div>
          <StringArrayField
            items={strList}
            disabled={disabled}
            placeholder={inferred.placeholder}
            onChange={(next) => onUpdate(next)}
          />
          {inferred.description && <span className={styles.hint}>{inferred.description}</span>}
        </div>
      );
    }

    if (inferred.type === 'boolean' || typeof fieldVal === 'boolean') {
      return (
        <div key={pathId} className={styles.jsonField}>
          <div className={styles.jsonFieldHead}>
            <label className={styles.checkRow}>
              <input
                type="checkbox"
                checked={Boolean(fieldVal)}
                disabled={disabled}
                onChange={(e) => onUpdate(e.target.checked)}
              />
              <span>{label}</span>
              {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
            </label>
            {onRemove && (
              <button type="button" className={styles.jsonIconBtn} aria-label={`删除字段 ${label}`} disabled={disabled} onClick={onRemove}>
                <Trash2 size={13} aria-hidden />
              </button>
            )}
          </div>
        </div>
      );
    }

    if (inferred.type === 'number' || inferred.type === 'integer' || typeof fieldVal === 'number') {
      return (
        <div key={pathId} className={styles.jsonField}>
          <div className={styles.jsonFieldHead}>
            <label htmlFor={`jf-${pathId}`}>
              {label}
              {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
            </label>
            {onRemove && (
              <button type="button" className={styles.jsonIconBtn} aria-label={`删除字段 ${label}`} disabled={disabled} onClick={onRemove}>
                <Trash2 size={13} aria-hidden />
              </button>
            )}
          </div>
          <input
            id={`jf-${pathId}`}
            type="number"
            inputMode={inferred.type === 'integer' ? 'numeric' : 'decimal'}
            value={fieldVal === undefined || fieldVal === null ? '' : String(fieldVal)}
            disabled={disabled}
            onChange={(e) => {
              const raw = e.target.value;
              if (raw === '') onUpdate('');
              else onUpdate(inferred.type === 'integer' ? Number.parseInt(raw, 10) : Number(raw));
            }}
            onKeyDown={handleKeyDown}
          />
          {inferred.description && <span className={styles.hint}>{inferred.description}</span>}
        </div>
      );
    }

    const strVal = typeof fieldVal === 'string' ? fieldVal : (fieldVal === null || fieldVal === undefined ? '' : String(fieldVal));
    if (options.length > 0) {
      return (
        <div key={pathId} className={styles.jsonField}>
          <div className={styles.jsonFieldHead}>
            <label htmlFor={`jf-${pathId}`}>
              {label}
              {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
            </label>
            {onRemove && (
              <button type="button" className={styles.jsonIconBtn} aria-label={`删除字段 ${label}`} disabled={disabled} onClick={onRemove}>
                <Trash2 size={13} aria-hidden />
              </button>
            )}
          </div>
          <select
            id={`jf-${pathId}`}
            value={strVal}
            disabled={disabled}
            onChange={(e) => onUpdate(e.target.value)}
          >
            <option value="">（留空）</option>
            {strVal && !options.some((opt) => opt.value === strVal) && (
              <option value={strVal}>{strVal}</option>
            )}
            {options.map((opt) => (
              <option key={opt.value} value={opt.value}>{opt.label}</option>
            ))}
          </select>
          {inferred.description && <span className={styles.hint}>{inferred.description}</span>}
        </div>
      );
    }

    const useTextarea = Boolean(
      inferred.multiline
      || strVal.length > 56
      || strVal.includes('\n')
      || /caption|desc|action|composition|prompt|detail|scene|background/i.test(key),
    );

    return (
      <div key={pathId} className={styles.jsonField}>
        <div className={styles.jsonFieldHead}>
          <label htmlFor={`jf-${pathId}`}>
            {label}
            {showKeyBadge && <code className={styles.jsonKeyBadge}>{key}</code>}
          </label>
          {onRemove && (
            <button type="button" className={styles.jsonIconBtn} aria-label={`删除字段 ${label}`} disabled={disabled} onClick={onRemove}>
              <Trash2 size={13} aria-hidden />
            </button>
          )}
        </div>
        {useTextarea ? (
          <textarea
            id={`jf-${pathId}`}
            value={strVal}
            rows={compact ? 2 : 3}
            disabled={disabled}
            placeholder={inferred.placeholder || `填写 ${label}…`}
            onChange={(e) => onUpdate(e.target.value)}
            onKeyDown={handleKeyDown}
          />
        ) : (
          <input
            id={`jf-${pathId}`}
            type="text"
            value={strVal}
            disabled={disabled}
            placeholder={inferred.placeholder || `填写 ${label}…`}
            onChange={(e) => onUpdate(e.target.value)}
            onKeyDown={handleKeyDown}
          />
        )}
        {inferred.description && <span className={styles.hint}>{inferred.description}</span>}
      </div>
    );
  }

  function renderAddFieldControl(
    pathId: string,
    targetObj: Record<string, unknown>,
    onUpdate: (next: Record<string, unknown>) => void,
  ) {
    if (addingPath !== pathId) {
      return (
        <button
          type="button"
          className={styles.jsonAddFieldBtn}
          disabled={disabled}
          onClick={() => {
            setAddingPath(pathId);
            setNewKeyName('');
            setNewKeyKind('string');
          }}
        >
          <Plus size={12} aria-hidden />添加自定义字段
        </button>
      );
    }

    const cleanKey = newKeyName.trim();
    const canAdd = Boolean(cleanKey && !Object.prototype.hasOwnProperty.call(targetObj, cleanKey));

    return (
      <div className={styles.jsonAddFieldForm}>
        <input
          type="text"
          value={newKeyName}
          placeholder="字段键名（如 style / lighting）"
          aria-label="新字段键名"
          onChange={(e) => setNewKeyName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && canAdd) {
              e.preventDefault();
              onUpdate({ ...targetObj, [cleanKey]: newValueForKind(newKeyKind) });
              setAddingPath(null);
            }
          }}
        />
        <select
          aria-label="新字段类型"
          value={newKeyKind}
          onChange={(e) => setNewKeyKind(e.target.value as FieldAddKind)}
        >
          <option value="string">文本</option>
          <option value="string_array">标签数组</option>
          <option value="object">子对象分组</option>
          <option value="object_array">条目列表</option>
        </select>
        <button
          type="button"
          className="button secondary small"
          disabled={!canAdd}
          onClick={() => {
            if (!canAdd) return;
            onUpdate({ ...targetObj, [cleanKey]: newValueForKind(newKeyKind) });
            setAddingPath(null);
          }}
        >
          确定
        </button>
        <button
          type="button"
          className={styles.jsonIconBtn}
          aria-label="取消添加"
          onClick={() => setAddingPath(null)}
        >
          <X size={13} aria-hidden />
        </button>
      </div>
    );
  }

  const rootProps = schemaProperties(effectiveSchema);
  const rootDeclaredKeys = Object.keys(rootProps);
  const rootExtraKeys = Object.keys(currentObject).filter((k) => !rootDeclaredKeys.includes(k));

  const sourceTextarea = (rows: number) => (
    <textarea
      id={id}
      aria-label={ariaLabel}
      className={styles.jsonSourceInput}
      value={value}
      disabled={disabled}
      rows={rows}
      spellCheck={false}
      placeholder={placeholder || '{"summary": {"caption": "..."}}'}
      onChange={(e) => onChange(e.target.value)}
      onPaste={handleSourcePaste}
      onKeyDown={handleKeyDown}
    />
  );

  return (
    <div className={styles.jsonEditor} data-compact={compact}>
      <div className={styles.jsonToolbar}>
        <div className={styles.jsonModeSwitch} role="group" aria-label="JSON 编辑视图">
          <button
            type="button"
            className={styles.jsonModeBtn}
            data-active={activeView === 'form'}
            aria-pressed={activeView === 'form'}
            disabled={disabled || !parsedResult.ok || Array.isArray(parsedResult.value)}
            title={!parsedResult.ok ? '请先修复 JSON 语法错误后再切换到表单视图' : '逐个字段填写'}
            onClick={() => setView('form')}
          >
            <ListTree size={13} aria-hidden />表单
          </button>
          <button
            type="button"
            className={styles.jsonModeBtn}
            data-active={activeView === 'source'}
            aria-pressed={activeView === 'source'}
            disabled={disabled}
            onClick={() => setView('source')}
          >
            <Code2 size={13} aria-hidden />JSON 源码
          </button>
        </div>

        <div className={styles.jsonToolActions}>
          {activeView === 'source' && (
            <>
              <button
                type="button"
                className={styles.jsonMiniBtn}
                disabled={disabled || !value.trim()}
                title="格式化 JSON 并自动去除 Markdown 围栏"
                onClick={handleFormat}
              >
                <Wand2 size={12} aria-hidden />格式化
              </button>
              <button
                type="button"
                className={styles.jsonMiniBtn}
                disabled={disabled || !parsedResult.ok || !value.trim()}
                title="压缩为单行紧凑 JSON"
                onClick={handleMinify}
              >
                压缩
              </button>
            </>
          )}
          {defaultContainer && !compact && (
            <button
              type="button"
              className={styles.jsonMiniBtn}
              disabled={disabled}
              title="恢复工作流默认 JSON 骨架"
              onClick={handleResetDefault}
            >
              <RotateCcw size={12} aria-hidden />重置骨架
            </button>
          )}
          {allowEmpty && value.trim() && (
            <button
              type="button"
              className={styles.jsonMiniBtn}
              disabled={disabled}
              onClick={() => onChange('')}
            >
              清空
            </button>
          )}
          {activeView === 'source' && (
            <button
              type="button"
              className={styles.jsonMiniBtn}
              disabled={disabled}
              title="全屏编辑 JSON"
              onClick={() => setFullscreen(true)}
            >
              <Maximize2 size={12} aria-hidden />放大
            </button>
          )}
        </div>
      </div>

      {activeView === 'form' ? (
        <div className={styles.jsonFormBody}>
          {rootDeclaredKeys.length === 0 && rootExtraKeys.length === 0 && (
            <p className="muted small">
              {allowEmpty
                ? '暂无固定 JSON 字段。可点击下方添加自定义字段，或切到「JSON 源码」粘贴片段。'
                : '当前 JSON 为空。可添加字段或切换到「JSON 源码」粘贴结构化 JSON。'}
            </p>
          )}
          {rootDeclaredKeys.map((key) => renderFieldNode(
            key,
            currentObject[key],
            rootProps[key],
            (nextVal) => emitObject({ ...currentObject, [key]: nextVal }),
            undefined,
            key,
            0,
          ))}
          {rootExtraKeys.length > 0 && (
            rootDeclaredKeys.length > 0 ? (
              <details className={styles.jsonGroup} open>
                <summary className={styles.jsonGroupSummary}>
                  <span className={styles.jsonGroupTitle}>
                    <strong>其他字段</strong>
                    <span className="pill">{rootExtraKeys.length}</span>
                  </span>
                </summary>
                <div className={styles.jsonGroupBody}>
                  {rootExtraKeys.map((key) => renderFieldNode(
                    key,
                    currentObject[key],
                    undefined,
                    (nextVal) => emitObject({ ...currentObject, [key]: nextVal }),
                    () => {
                      const nextObj = { ...currentObject };
                      delete nextObj[key];
                      emitObject(nextObj);
                    },
                    key,
                    1,
                  ))}
                </div>
              </details>
            ) : (
              rootExtraKeys.map((key) => renderFieldNode(
                key,
                currentObject[key],
                undefined,
                (nextVal) => emitObject({ ...currentObject, [key]: nextVal }),
                () => {
                  const nextObj = { ...currentObject };
                  delete nextObj[key];
                  emitObject(nextObj);
                },
                key,
                0,
              ))
            )
          )}
          {renderAddFieldControl('__root__', currentObject, emitObject)}
        </div>
      ) : (
        <div className={styles.jsonSourceWrap}>
          {sourceTextarea(compact ? 5 : 9)}
          <div className={styles.jsonStatusRow} data-valid={parsedResult.ok}>
            {parsedResult.ok ? (
              <span className={styles.jsonValidBadge}>
                <CheckCircle2 size={13} aria-hidden />
                {value.trim() ? 'JSON 格式合法' : (allowEmpty ? '留空（未启用片段）' : 'JSON 合法')}
              </span>
            ) : (
              <span className={styles.jsonErrorBadge} role="alert">
                <AlertCircle size={13} aria-hidden />
                {parsedResult.error}
              </span>
            )}
          </div>
        </div>
      )}

      {fullscreen && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={() => setFullscreen(false)}>
          <section
            className={`${styles.dialog} ${styles.jsonFullscreenDialog}`}
            role="dialog"
            aria-modal="true"
            aria-label={`${ariaLabel} - 全屏编辑`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className={styles.cardHead}>
              <h2>{ariaLabel}（JSON 源码）</h2>
              <div className={styles.jsonToolActions}>
                <button type="button" className="button secondary small" onClick={handleFormat}>
                  <Wand2 size={13} aria-hidden />格式化
                </button>
                <button type="button" className="button secondary small" disabled={!parsedResult.ok} onClick={handleMinify}>
                  压缩
                </button>
                <button
                  type="button"
                  className={styles.iconGhost}
                  aria-label="退出全屏"
                  onClick={() => setFullscreen(false)}
                >
                  <Minimize2 size={17} aria-hidden />
                </button>
              </div>
            </div>
            {sourceTextarea(20)}
            <div className={styles.jsonStatusRow} data-valid={parsedResult.ok}>
              {parsedResult.ok ? (
                <span className={styles.jsonValidBadge}>
                  <CheckCircle2 size={13} aria-hidden />JSON 格式合法
                </span>
              ) : (
                <span className={styles.jsonErrorBadge} role="alert">
                  <AlertCircle size={13} aria-hidden />{parsedResult.error}
                </span>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
