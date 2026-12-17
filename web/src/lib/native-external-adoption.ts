export type ExternalRuntimeSlotConflict = {
  code: string;
  message: string;
  action?: 'wait' | 'instances' | 'stop_current' | 'stop_standby' | 'cancel_recovery' | string;
  instance_id?: string | null;
  job_id?: string | null;
  plan_id?: string | null;
};

export type ExternalRuntimeItem = {
  candidate_id: string | null;
  endpoint_hint: string;
  spec: {
    variant?: string;
    accelerator?: string;
    shape?: string;
  } | null;
  spec_label?: string | null;
  memory_tier?: string | null;
  started_at: string | null;
  eligible: boolean;
  reason_code: string | null;
  reason_message?: string | null;
};

export type ExternalRuntimesResponse = {
  account_id: string;
  account_alias?: string | null;
  drive_account_id?: string | null;
  drive_account_alias?: string | null;
  checked_at: string;
  expires_at: string;
  ttl_seconds?: number;
  native_slot_conflict?: ExternalRuntimeSlotConflict | null;
  items: ExternalRuntimeItem[];
};

export type ExternalAdoptionPanelState = {
  accountId: string;
  requestSeq: number;
  loading: boolean;
  error: string;
  result: ExternalRuntimesResponse | null;
  selectedCandidateId: string | null;
  confirmOpen: boolean;
  expired: boolean;
};

export function createInitialAdoptionPanelState(initialAccountId: string): ExternalAdoptionPanelState {
  return {
    accountId: initialAccountId,
    requestSeq: 0,
    loading: false,
    error: '',
    result: null,
    selectedCandidateId: null,
    confirmOpen: false,
    expired: false,
  };
}

export function onAdoptionAccountChange(
  state: ExternalAdoptionPanelState,
  nextAccountId: string,
): ExternalAdoptionPanelState {
  return {
    ...state,
    accountId: nextAccountId,
    requestSeq: state.requestSeq + 1,
    loading: false,
    error: '',
    result: null,
    selectedCandidateId: null,
    confirmOpen: false,
    expired: false,
  };
}

export function onAdoptionDiscoverStart(
  state: ExternalAdoptionPanelState,
): { state: ExternalAdoptionPanelState; seq: number } {
  const seq = state.requestSeq + 1;
  return {
    seq,
    state: {
      ...state,
      requestSeq: seq,
      loading: true,
      error: '',
      selectedCandidateId: null,
      confirmOpen: false,
      expired: false,
    },
  };
}

export function onAdoptionDiscoverSuccess(
  state: ExternalAdoptionPanelState,
  seq: number,
  response: ExternalRuntimesResponse,
): ExternalAdoptionPanelState {
  // Discard late responses from superseded account switches or refreshes.
  if (seq !== state.requestSeq || response.account_id !== state.accountId) {
    return state;
  }
  // Never pre-select even when there is only 1 eligible item.
  return {
    ...state,
    loading: false,
    error: '',
    result: response,
    selectedCandidateId: null,
    confirmOpen: false,
    expired: false,
  };
}

export function onAdoptionDiscoverError(
  state: ExternalAdoptionPanelState,
  seq: number,
  message: string,
): ExternalAdoptionPanelState {
  if (seq !== state.requestSeq) {
    return state;
  }
  return {
    ...state,
    loading: false,
    error: message || '查询外部实例失败，请稍后重试',
    result: null,
    selectedCandidateId: null,
    confirmOpen: false,
    expired: false,
  };
}

export function onAdoptionCandidateExpired(
  state: ExternalAdoptionPanelState,
): ExternalAdoptionPanelState {
  if (state.expired && !state.selectedCandidateId && !state.confirmOpen) {
    return state;
  }
  return {
    ...state,
    selectedCandidateId: null,
    confirmOpen: false,
    expired: true,
  };
}

export function selectAdoptionCandidate(
  state: ExternalAdoptionPanelState,
  candidateId: string | null,
): ExternalAdoptionPanelState {
  if (!candidateId || state.expired || !state.result) {
    return { ...state, selectedCandidateId: null, confirmOpen: false };
  }
  const match = state.result.items.find(item => item.eligible && item.candidate_id === candidateId);
  if (!match) {
    return { ...state, selectedCandidateId: null, confirmOpen: false };
  }
  return {
    ...state,
    selectedCandidateId: match.candidate_id,
    confirmOpen: false,
  };
}

export function buildAdoptionConfirmCopy(params: {
  accountLabel: string;
  specLabel: string;
  endpointHint: string;
}): { lead: string; warning: string } {
  const account = params.accountLabel.trim() || '当前账号';
  const gpu = params.specLabel.trim() || '未知 GPU';
  const hint = params.endpointHint.trim() || '未知';
  return {
    lead: `将接管「${account}」的 ${gpu}（${hint}），并在这台虚拟机上安装和运行 ComfyUI。请先保存 Notebook，确认没有其他任务或不可信代码，再停止通过浏览器操作这台机器。`,
    warning:
      '接管生效后，即使启动失败，Studio 也会管理并最终释放整台虚拟机。停止、到期或触发控费保护时，浏览器会话也会终止。未同步的本地文件可能丢失。接管前已产生的 Colab 费用仍会计入账号。',
  };
}
