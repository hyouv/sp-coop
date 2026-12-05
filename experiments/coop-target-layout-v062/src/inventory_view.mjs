// Full authoritative inventory for bot training. This changes observations only;
// game storage, legality, expiry and every action remain in the pinned Match.
export function fullOwn(ps) {
  return {...ps.privateView(),temp:ps.temp.map(p=>p?ps.pieceView(p):null)};
}
